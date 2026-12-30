// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma4 SWA window host-RAM snapshot/restore (issue #1063).
//!
//! The SWA ring is a fixed per-session cyclic buffer of physical slots
//! (`session_cache.rs` `allocate_paged_blocks` / `ensure_paged_block_capacity`):
//! writing logical page `P` overwrites whatever physical slot held page `P-S`.
//! A radix cache entry's `block_refs` only ever cover the FA-class layers — no
//! SWA KV is captured there. `from_radix_hit` fills the SWA block-table with
//! synthetic `P % S` ring-slot values, which are only correct if the physical
//! ring slots actually hold that boundary's window bytes. Without an offload
//! store configured, nothing reconstructs them, so a radix hit on a Gemma4
//! session silently replays over WRONG SWA context.
//!
//! This module captures each chunk-boundary's SWA window into host RAM
//! (a plain memcpy off the USM-shared SWA slab — not a PCIe transfer) so a
//! later radix hit can scatter the exact bytes back before replay, instead of
//! attending to whatever the ring currently holds.
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};

use laiath_cache::radix::TokenId;

/// A raw USM pointer carried across the mpsc channel to the worker thread.
/// SAFETY: mirrors `disk_backing::UsmSlice` — the pointer addresses the
/// engine's `malloc_shared` SWA slab (owned by `EngineState` via `Arc`, lives
/// for the cdylib lifetime), and Change 4 (session_cache.rs notify-gates)
/// ensures the physical ring slot is not overwritten while a capture reads it.
#[derive(Copy, Clone)]
struct RawSlice {
    ptr: usize,
    len: usize,
}
unsafe impl Send for RawSlice {}

struct Job {
    id: u64,
    key: Vec<TokenId>,
    slices: Vec<RawSlice>,
    total: usize,
    /// `Some` on discrete GPUs (`SharedKvBacking::is_shared == false`): the
    /// window bytes, already copied device->host by `enqueue` on the caller
    /// (engine) thread, so the worker never submits to the compute queue.
    /// `None` on integrated UMA (`malloc_shared`), where the worker reads
    /// `slices` directly (the doc-comment's "plain memcpy off the USM-shared
    /// SWA slab" holds).
    owned: Option<Vec<u8>>,
}

#[derive(Default)]
struct SnapshotCache {
    map: HashMap<Vec<TokenId>, (Arc<Vec<u8>>, u64)>,
    tick: u64,
    /// Turn-tip keys (t308): key -> owner prompt length. A tip is queued here
    /// before its job is sent and is resident once it is also in `map`. Tips
    /// never evict grid keys (see `worker_loop`).
    tips: HashMap<Vec<TokenId>, usize>,
    /// Resident-tip budget, separate from the grid `cap` (RV-4): grid keys never evict a tip
    /// and a tip never drops itself while the budget has room. 0 = the grid `cap`.
    tip_cap: usize,
    /// In-flight TIP job id -> the key it carries. The tip-or-grid decision at publish time is
    /// made from the job, not the key: a grid job of a key that also has a tip in flight lands
    /// as grid. An in-flight tip job of a key blocks every new job of that key.
    tip_jobs: HashMap<u64, Vec<TokenId>>,
    /// Prompt-offset-hint keys: a resident hint key counts in the grid pool (grid + hint <= the
    /// pool size) with its own sub-limit `hint_cap`; a grid insert evicts a grid key before it
    /// evicts a hint, and a tip insert never evicts one. Set by `enqueue_hint` before the job is
    /// sent; cleared on eviction, release or a job that never lands.
    hints: HashSet<Vec<TokenId>>,
    /// Most resident hint keys (`swa_hint_cap` of the grid pool size); 0 = unset (no limit).
    hint_cap: usize,
    /// Hashes of evicted keys (bounded FIFO `EVICTED_HASH_BOUND`); `publish` removes a key's hash.
    evicted: HashSet<u64>,
    evicted_order: std::collections::VecDeque<u64>,
    /// Lifetime counters.
    captured_grid: u64,
    captured_tip: u64,
    captured_hint: u64,
    evicted_grid: u64,
    evicted_tip: u64,
    evicted_hint: u64,
    /// Hashes of resident keys whose radix path was seen present at a sweep (`sweep_unreachable`).
    anchored: HashSet<u64>,
    /// Lifetime counts of snapshots released because their radix path vanished.
    released_grid: u64,
    released_tip: u64,
    released_hint: u64,
    /// Reuse pins: key -> live `SwaSnapshotPin` count. A pinned key is never an eviction or
    /// release victim (an admitted request restores it later, `pin_for_reuse`).
    pins: HashMap<Vec<TokenId>, usize>,
}

/// Whether `key` holds at least one live reuse pin.
fn pinned(c: &SnapshotCache, key: &[TokenId]) -> bool {
    c.pins.get(key).is_some_and(|n| *n > 0)
}

/// A reuse pin on one resident snapshot (`SwaWindowStager::pin_for_reuse`): while it lives the
/// key is exempt from every eviction and release, so a request admitted with this boundary finds
/// it at restore. Dropping it removes the pin; the key is then evictable again as before.
pub struct SwaSnapshotPin {
    cache: Arc<Mutex<SnapshotCache>>,
    key: Vec<TokenId>,
}

impl Drop for SwaSnapshotPin {
    fn drop(&mut self) {
        // A poisoned lock leaves the pin counted (the stager is unusable anyway).
        if let Ok(mut c) = self.cache.lock() {
            if let Some(n) = c.pins.get_mut(&self.key) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    c.pins.remove(&self.key);
                }
            }
        }
    }
}

type ReachProbe = Box<dyn Fn(&[TokenId]) -> bool + Send + Sync>;

/// Snapshot counters and residency of the stager (lifetime counts, current resident counts).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SwaSnapshotStats {
    pub captured_grid: u64,
    pub captured_tip: u64,
    pub captured_hint: u64,
    pub evicted_grid: u64,
    pub evicted_tip: u64,
    pub evicted_hint: u64,
    pub released_grid: u64,
    pub released_tip: u64,
    pub released_hint: u64,
    pub resident_grid: usize,
    pub resident_tip: usize,
    pub resident_hint: usize,
}

/// Async host-RAM stager for Gemma4 SWA window snapshots. Constructed only
/// when `is_gemma4() && fa.swa_window_blocks.is_some() && offload_store.is_none()`
/// (see `EngineState::from_config`); `None` on every other config, so this is a
/// strict no-op for Qwen / homogeneous pools / the offload-enabled config
/// (which already has its own disk-based P7 mechanism).
pub struct SwaWindowStager {
    tx: Mutex<Option<std::sync::mpsc::SyncSender<Job>>>,
    done: Arc<(Mutex<HashSet<u64>>, Condvar)>,
    next_id: std::sync::atomic::AtomicU64,
    cache: Arc<Mutex<SnapshotCache>>,
    boundary_step: usize,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Grid pool size G: resident grid + hint keys never exceed it (tips have `tip_cap` on top).
    cap: usize,
    /// Whether a key's radix path is still in the tree (`None`: no coupling).
    probe: Mutex<Option<ReachProbe>>,
    /// Tail snapshots (turn tips + off-grid hint keys) on. Off (the engine default,
    /// `--gemma4-swa-tail-snapshots` unset): `enqueue_tip` captures nothing and `enqueue_hint`
    /// is a plain grid `enqueue` (the pre-tail stager).
    tails_on: bool,
}

impl SwaWindowStager {
    /// `cap`: grid pool size G, the max number of resident grid + hint snapshots (LRU by `tick`;
    /// hints are limited to `swa_hint_cap(cap)` of them). Turn tips have their own `tip_cap`
    /// (`new`: `cap`; the engine passes the carved-out budget of `swa_snapshot_budgets`).
    /// `boundary_step`: only keys whose length is a multiple of this are
    /// admitted (see `enqueue` doc) — the same cadence `derive_fa_snap_pos`
    /// (`state.rs:164-182`) uses to compute reuse candidates.
    pub fn new(cap: usize, boundary_step: usize) -> Arc<Self> {
        Self::with_tip_cap(cap, cap, boundary_step)
    }

    /// As `new`, with `tip_cap` resident turn tips kept apart from the `cap` grid keys (RV-4).
    pub fn with_tip_cap(cap: usize, tip_cap: usize, boundary_step: usize) -> Arc<Self> {
        Self::with_budgets(cap, tip_cap, boundary_step, true)
    }

    /// As `with_tip_cap`; `tails_on == false` turns tips and hint keys off (see `tails_on`).
    pub fn with_budgets(
        cap: usize,
        tip_cap: usize,
        boundary_step: usize,
        tails_on: bool,
    ) -> Arc<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(1);
        let done: Arc<(Mutex<HashSet<u64>>, Condvar)> =
            Arc::new((Mutex::new(HashSet::new()), Condvar::new()));
        let cap = cap.max(1);
        let cache: Arc<Mutex<SnapshotCache>> = Arc::new(Mutex::new(SnapshotCache {
            tip_cap: tip_cap.max(1),
            hint_cap: swa_hint_cap(cap),
            ..SnapshotCache::default()
        }));
        let boundary_step = boundary_step.max(1);

        let done_worker = Arc::clone(&done);
        let cache_worker = Arc::clone(&cache);
        let worker = std::thread::Builder::new()
            .name("swa-window-stager".to_string())
            .spawn(move || {
                worker_loop(rx, done_worker, cache_worker, cap);
            })
            .ok();

        Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            done,
            next_id: std::sync::atomic::AtomicU64::new(1),
            cache,
            boundary_step,
            worker: Mutex::new(worker),
            cap,
            probe: Mutex::new(None),
            tails_on,
        })
    }

    /// Whether tail snapshots (turn tips, hint keys) are on for this stager.
    pub fn tail_snapshots_on(&self) -> bool {
        self.tails_on
    }

    /// Install the radix reach probe: `true` when the key's path is still in the tree.
    pub fn set_reach_probe(&self, probe: ReachProbe) {
        if let Ok(mut p) = self.probe.lock() {
            *p = Some(probe);
        }
    }

    /// Release resident snapshots whose radix path was seen in the tree and is gone now.
    /// A key never seen present (request still in prefill) and a key with an in-flight tip
    /// job are never released.
    fn sweep_unreachable(&self) {
        let keys: Vec<Vec<TokenId>> = {
            let Ok(p) = self.probe.lock() else { return };
            if p.is_none() {
                return;
            }
            drop(p);
            let Ok(c) = self.cache.lock() else { return };
            c.map.keys().cloned().collect()
        };
        let reach: Vec<bool> = {
            let Ok(p) = self.probe.lock() else { return };
            let Some(f) = p.as_ref() else { return };
            keys.iter().map(|k| f(k)).collect()
        };
        let Ok(mut c) = self.cache.lock() else { return };
        for (k, present) in keys.into_iter().zip(reach) {
            if !c.map.contains_key(&k) || pinned(&c, &k) {
                continue;
            }
            let h = key_hash(&k);
            if present {
                c.anchored.insert(h);
            } else if c.anchored.contains(&h) && !c.tip_jobs.values().any(|j| *j == k) {
                release_key(&mut c, &k);
            }
        }
    }
}

/// Copy `len` bytes from device-only VRAM (`src`) into `dst` via a real SYCL
/// queue d2h memcpy. Called by `SwaWindowStager::enqueue` on the caller
/// (engine) thread, never by the worker: with the d2h submitted to the compute
/// queue from the worker thread during a Gemma4 prefill, the request hung on
/// B70 (both threads blocked in a Level Zero driver mutex, the engine one
/// under a signal handler in `moe_forward_gemma4`); moving it here removed
/// the hang.
/// Only reachable when `is_shared == false`, which requires the `sycl`
/// feature (only a real discrete-GPU build sets it) — the
/// `not(sycl)` arm is unreachable in practice (mock-kernels builds have no
/// discrete-GPU path) and exists only so this file compiles for both feature
/// sets without a crate-wide `#![cfg(feature = "sycl")]` gate.
#[cfg(feature = "sycl")]
fn d2h_copy(dst: &mut [u8], src: *const u8) -> i32 {
    unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(dst.as_mut_ptr(), src, dst.len() as i64) }
}
#[cfg(not(feature = "sycl"))]
fn d2h_copy(dst: &mut [u8], src: *const u8) -> i32 {
    // SAFETY: unreachable with real device-only memory in a non-sycl build.
    dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src, dst.len()) });
    0
}

/// The worker thread reads jobs off `rx`, gathers each USM slice into an
/// owned `Vec<u8>`, and publishes it into `cache` before marking `id` done in
/// `done` — the marking happens unconditionally, so a `wait_complete` caller
/// can never hang on a worker-side failure (e.g. a length mismatch just logs
/// a warning and skips the cache insert; `done` is still marked below).
fn worker_loop(
    rx: std::sync::mpsc::Receiver<Job>,
    done: Arc<(Mutex<HashSet<u64>>, Condvar)>,
    cache: Arc<Mutex<SnapshotCache>>,
    cap: usize,
) {
    while let Ok(job) = rx.recv() {
        let buf: Vec<u8> = match job.owned {
            // Discrete GPU: `enqueue` already copied the bytes on the caller thread.
            Some(bytes) => bytes,
            None => {
                let mut buf: Vec<u8> = Vec::with_capacity(job.total);
                for s in &job.slices {
                    // SAFETY: see `RawSlice` doc — the byte range is a live SWA
                    // ring slot whose overwrite is notify-gated
                    // (session_cache.rs Change 4) until this read completes, and
                    // `owned == None` means the caller passed `is_shared == true`:
                    // the pointer is CPU-dereferenceable `malloc_shared`
                    // (integrated UMA).
                    let bytes = unsafe { std::slice::from_raw_parts(s.ptr as *const u8, s.len) };
                    buf.extend_from_slice(bytes);
                }
                buf
            }
        };

        if buf.len() == job.total {
            if let Ok(mut c) = cache.lock() {
                publish(&mut c, job.id, job.key.clone(), buf, cap);
            }
        } else {
            if let Ok(mut c) = cache.lock() {
                // No stale `tips` entry may mark a later grid key as a tip; a failed GRID job
                // leaves an in-flight tip's entry alone.
                fail_job(&mut c, job.id, &job.key);
            }
            tracing::warn!(
                event = "swa_snapshot_capture_len_mismatch",
                got = buf.len(),
                want = job.total,
            );
        }

        if let Ok(mut d) = done.0.lock() {
            d.insert(job.id);
            done.1.notify_all();
        }
    }
}

/// Failed capture (length mismatch): drop the `tips` entry only when the failed job is the tip job.
fn fail_job(c: &mut SnapshotCache, job_id: u64, key: &[TokenId]) {
    if c.tip_jobs.remove(&job_id).is_some() {
        c.tips.remove(key);
    }
    if !c.map.contains_key(key) {
        c.hints.remove(key);
    }
}

/// Register a tip job unless `key` became resident meanwhile (then nothing changes, `false`).
fn register_tip_job(c: &mut SnapshotCache, id: u64, key: &[TokenId], owner_len: usize) -> bool {
    if c.map.contains_key(key) {
        return false;
    }
    c.tips.insert(key.to_vec(), owner_len);
    c.tip_jobs.insert(id, key.to_vec());
    true
}

/// Resident `(grid, tip, hint)` counts: hint = `map` and `hints`; tip = `map` and `tips` minus
/// hints; grid = the rest.
fn resident_counts(c: &SnapshotCache) -> (usize, usize, usize) {
    let hints = c.hints.iter().filter(|k| c.map.contains_key(*k)).count();
    let tips = c
        .tips
        .keys()
        .filter(|k| c.map.contains_key(*k) && !c.hints.contains(*k))
        .count();
    (c.map.len().saturating_sub(tips + hints), tips, hints)
}

/// Kind of a key: `hint` if in `hints`, else `tip` if in `tips`, else `grid`.
fn kind_of(c: &SnapshotCache, key: &[TokenId]) -> &'static str {
    if c.hints.contains(key) {
        "hint"
    } else if c.tips.contains_key(key) {
        "tip"
    } else {
        "grid"
    }
}

fn key_hash(key: &[TokenId]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut h);
    h.finish()
}

/// Bound of the evicted-key hash set (FIFO drop of the oldest).
const EVICTED_HASH_BOUND: usize = 4096;

/// Insert a finished capture. A job of a key in `hints` lands as a hint; otherwise a tip job
/// lands as a tip only while `tips` still holds its key (a grid enqueue of the same key may have
/// promoted it); a grid job always lands as grid. `cap` is the grid pool size G: grid + hint
/// entries are held to it by `enforce_pool`, tips to `tip_cap`.
fn publish(c: &mut SnapshotCache, job_id: u64, key: Vec<TokenId>, buf: Vec<u8>, cap: usize) {
    c.tick += 1;
    let tick = c.tick;
    let tip_job = c.tip_jobs.remove(&job_id).is_some();
    let is_hint = c.hints.contains(&key);
    let is_tip = !is_hint && tip_job && c.tips.contains_key(&key);
    if !tip_job || is_hint {
        c.tips.remove(&key);
    }
    c.map.insert(key.clone(), (Arc::new(buf), tick));
    let h = key_hash(&key);
    c.anchored.remove(&h);
    if c.evicted.remove(&h) {
        c.evicted_order.retain(|x| *x != h);
    }
    if is_hint {
        c.captured_hint += 1;
        enforce_pool(c, &key, cap);
    } else if is_tip {
        c.captured_tip += 1;
        let (_, tips, _) = resident_counts(c);
        let tip_cap = if c.tip_cap == 0 { cap } else { c.tip_cap };
        if tips > tip_cap {
            evict_tip(c, &key, cap);
        }
    } else {
        c.captured_grid += 1;
        enforce_pool(c, &key, cap);
    }
    let (resident_grid, resident_tip, resident_hint) = resident_counts(c);
    tracing::info!(
        event = "swa_snapshot_captured",
        kind = if is_hint { "hint" } else if is_tip { "tip" } else { "grid" },
        key_len = key.len(),
        key_hash = h,
        resident_grid,
        resident_tip,
        captured_grid = c.captured_grid,
        captured_tip = c.captured_tip,
        resident_hint,
        captured_hint = c.captured_hint,
    );
}

/// Remove `key`, remember its hash as evicted, count it and log the eviction.
fn remove_evicted(c: &mut SnapshotCache, key: &[TokenId], kind: &'static str, cap: usize) {
    c.map.remove(key);
    c.tips.remove(key);
    c.hints.remove(key);
    let h = key_hash(key);
    c.anchored.remove(&h);
    if c.evicted.insert(h) {
        c.evicted_order.push_back(h);
        while c.evicted_order.len() > EVICTED_HASH_BOUND {
            if let Some(old) = c.evicted_order.pop_front() {
                c.evicted.remove(&old);
            }
        }
    }
    match kind {
        "tip" => c.evicted_tip += 1,
        "hint" => c.evicted_hint += 1,
        _ => c.evicted_grid += 1,
    }
    let (resident_grid, resident_tip, resident_hint) = resident_counts(c);
    tracing::info!(
        event = "swa_snapshot_evicted",
        cap,
        kind,
        key_len = key.len(),
        key_hash = h,
        resident_grid,
        resident_tip,
        evicted_grid = c.evicted_grid,
        evicted_tip = c.evicted_tip,
        resident_hint,
        evicted_hint = c.evicted_hint,
    );
}

/// Release `key` (its radix path is gone): like `remove_evicted` for the evicted-hash set, but
/// counted as a release and logged `swa_snapshot_released`.
fn release_key(c: &mut SnapshotCache, key: &[TokenId]) {
    let kind = kind_of(c, key);
    c.map.remove(key);
    c.tips.remove(key);
    c.hints.remove(key);
    let h = key_hash(key);
    c.anchored.remove(&h);
    if c.evicted.insert(h) {
        c.evicted_order.push_back(h);
        while c.evicted_order.len() > EVICTED_HASH_BOUND {
            if let Some(old) = c.evicted_order.pop_front() {
                c.evicted.remove(&old);
            }
        }
    }
    match kind {
        "tip" => c.released_tip += 1,
        "hint" => c.released_hint += 1,
        _ => c.released_grid += 1,
    }
    let (resident_grid, resident_tip, resident_hint) = resident_counts(c);
    tracing::info!(
        event = "swa_snapshot_released",
        kind,
        key_len = key.len(),
        resident_grid,
        resident_tip,
        released_grid = c.released_grid,
        released_tip = c.released_tip,
        resident_hint,
        released_hint = c.released_hint,
    );
}

/// Hold the grid pool after inserting (or re-flagging) `new_key`: resident hints <= `hint_cap`
/// (the oldest other hint goes), then grid + hint <= `cap` (a grid key other than `new_key`
/// goes first, else the oldest other hint). Tips are never touched. Stops when nothing is evictable.
fn enforce_pool(c: &mut SnapshotCache, new_key: &[TokenId], cap: usize) {
    let hint_cap = if c.hint_cap == 0 { cap } else { c.hint_cap };
    loop {
        let (_, _, hints) = resident_counts(c);
        if hints <= hint_cap {
            break;
        }
        let before = c.map.len();
        evict_hint(c, new_key, cap);
        if c.map.len() == before && c.hints.contains(new_key) {
            evict_new_key(c, new_key, cap);
        }
        if c.map.len() == before {
            break;
        }
    }
    loop {
        let (grid, _, hints) = resident_counts(c);
        if grid + hints <= cap {
            break;
        }
        let before = c.map.len();
        let other_grid = c.map.keys().any(|k| {
            k.as_slice() != new_key
                && !c.tips.contains_key(k)
                && !c.hints.contains(k)
                && !pinned(c, k)
        });
        if other_grid {
            evict_grid(c, new_key, cap);
        } else {
            evict_hint(c, new_key, cap);
        }
        if c.map.len() == before && !c.tips.contains_key(new_key) {
            evict_new_key(c, new_key, cap);
        }
        if c.map.len() == before {
            break;
        }
    }
}

/// Last fallback of `enforce_pool` (as `evict_tip`): no other unpinned victim exists, so the
/// resident, unpinned `new_key` itself goes. A pinned `new_key` stays (nothing happens).
fn evict_new_key(c: &mut SnapshotCache, new_key: &[TokenId], cap: usize) {
    if c.map.contains_key(new_key) && !pinned(c, new_key) {
        let kind = if c.hints.contains(new_key) { "hint" } else { "grid" };
        remove_evicted(c, new_key, kind, cap);
    }
}

/// One tip eviction after inserting tip `new_key` over `cap` (t316 rule): among resident tips
/// other than `new_key`, the oldest superseded tip (a strict prefix of another resident tip),
/// else the oldest tip; with no other tip resident, `new_key` itself. Never touches grid keys.
fn evict_tip(c: &mut SnapshotCache, new_key: &[TokenId], cap: usize) {
    let other_tips: Vec<&Vec<TokenId>> = c
        .tips
        .keys()
        .filter(|k| {
            k.as_slice() != new_key
                && c.map.contains_key(*k)
                && !c.hints.contains(*k)
                && !pinned(c, k)
        })
        .collect();
    let tick_of = |k: &&Vec<TokenId>| c.map.get(*k).map(|(_, t)| *t).unwrap_or(u64::MAX);
    let superseded = other_tips
        .iter()
        .filter(|k| {
            c.tips.keys().any(|o| {
                o.len() > k.len()
                    && c.map.contains_key(o)
                    && !c.hints.contains(o)
                    && o.starts_with(k.as_slice())
            })
        })
        .min_by_key(|k| tick_of(k))
        .map(|k| (*k).clone());
    let victim: Vec<TokenId> = if let Some(k) = superseded {
        k
    } else if let Some(k) = other_tips.iter().min_by_key(|k| tick_of(k)) {
        (*k).clone()
    } else if !pinned(c, new_key) {
        new_key.to_vec()
    } else {
        return;
    };
    remove_evicted(c, &victim, "tip", cap);
}

/// One hint eviction after inserting hint `new_key` over `cap`: the oldest-tick resident hint
/// key other than `new_key`; none -> no eviction.
fn evict_hint(c: &mut SnapshotCache, new_key: &[TokenId], cap: usize) {
    let victim = c
        .hints
        .iter()
        .filter(|k| k.as_slice() != new_key && !pinned(c, k))
        .filter_map(|k| c.map.get(k).map(|(_, t)| (*t, k)))
        .min_by_key(|(t, _)| *t)
        .map(|(_, k)| k.clone());
    if let Some(v) = victim {
        remove_evicted(c, &v, "hint", cap);
    }
}

/// One grid eviction after inserting grid `new_key` over `cap`. Protected: for each resident tip
/// the longest resident grid key that is a prefix of it. Victim = oldest unprotected grid key
/// other than `new_key`; when none, the oldest grid key other than `new_key`.
fn evict_grid(c: &mut SnapshotCache, new_key: &[TokenId], cap: usize) {
    let grid: Vec<&Vec<TokenId>> = c
        .map
        .keys()
        .filter(|k| !c.tips.contains_key(*k) && !c.hints.contains(*k))
        .collect();
    let mut protected: HashSet<&Vec<TokenId>> = HashSet::new();
    for t in c.tips.keys().filter(|t| c.map.contains_key(*t)) {
        if let Some(g) = grid
            .iter()
            .filter(|g| t.starts_with(g.as_slice()))
            .max_by_key(|g| g.len())
        {
            protected.insert(*g);
        }
    }
    let tick_of = |k: &&Vec<TokenId>| c.map.get(*k).map(|(_, t)| *t).unwrap_or(u64::MAX);
    let victim = grid
        .iter()
        .filter(|k| k.as_slice() != new_key && !protected.contains(**k) && !pinned(c, k))
        .min_by_key(|k| tick_of(k))
        .or_else(|| {
            grid.iter()
                .filter(|k| k.as_slice() != new_key && !pinned(c, k))
                .min_by_key(|k| tick_of(k))
        })
        .map(|k| (*k).clone());
    if let Some(v) = victim {
        remove_evicted(c, &v, "grid", cap);
    }
}

impl SwaWindowStager {
    /// Enqueue an async capture of `slices` (raw USM `(ptr, len)` pairs, as
    /// produced by `SharedKvBacking::gather_window_slices_swa_only`) under
    /// `key` (the exact radix insert-token path used at both capture and
    /// reuse). Returns `None` (never blocks) when:
    ///   - `key` is already cached (idempotent — no duplicate capture), or
    ///   - the bounded channel is full (backpressure — logged, not fatal;
    ///     the boundary simply has no snapshot and the reuse-eligibility gate
    ///     refuses reuse for it, so correctness is preserved at the cost of a
    ///     TTFT win for that boundary), or
    ///   - `key.len()` is not a multiple of `boundary_step` — such a key can
    ///     never be looked up by a `derive_fa_snap_pos`-derived reuse attempt
    ///     (`state.rs:164-182` only ever emits step-aligned candidates), so
    ///     storing it would waste a ~200MiB resident slot and could LRU-evict
    ///     a reachable boundary for nothing.
    ///
    /// `is_shared`: whether `slices`' pointers are CPU-dereferenceable —
    /// pass the source `SharedKvBacking::is_shared` (`true` on integrated
    /// UMA, `false` on discrete VRAM, where this call copies the bytes via
    /// `laiath_gpu_memcpy_d2h` on the caller thread before handing them to
    /// the worker; a failed copy returns `None`, so no capture is recorded).
    pub fn enqueue(
        &self,
        key: Vec<TokenId>,
        slices: Vec<(*const u8, usize)>,
        total: usize,
        is_shared: bool,
    ) -> Option<u64> {
        if key.len() % self.boundary_step != 0 {
            return None;
        }
        self.enqueue_inner(key, None, slices, total, is_shared)
    }

    /// Turn-tip variant of `enqueue` (t308): admits an off-grid, page-aligned
    /// key (no `boundary_step` check) and records `owner_len`, the prompt
    /// length that saved it, in `tips`. `None` on a duplicate, backpressure or
    /// a failed d2h; the `tips` entry is then removed again.
    pub fn enqueue_tip(
        &self,
        key: Vec<TokenId>,
        owner_len: usize,
        slices: Vec<(*const u8, usize)>,
        total: usize,
        is_shared: bool,
    ) -> Option<u64> {
        if !self.tails_on {
            return None;
        }
        self.enqueue_inner(key, Some(owner_len), slices, total, is_shared)
    }

    /// Prompt-offset-hint variant of `enqueue`: admits an off-grid key (no `boundary_step`
    /// check) and marks it a hint (grid-pool member, sub-limit `swa_hint_cap`; a tip insert never
    /// evicts it, a grid insert evicts grid keys first). A resident
    /// key (grid or tip) becomes a hint without a new job. `None` on a duplicate, an in-flight
    /// tip job of the key (it lands as the hint), backpressure or a failed d2h.
    /// Tail snapshots off: a plain grid `enqueue` (an off-grid key is dropped, no hint flag).
    pub fn enqueue_hint(
        &self,
        key: Vec<TokenId>,
        slices: Vec<(*const u8, usize)>,
        total: usize,
        is_shared: bool,
    ) -> Option<u64> {
        if !self.tails_on {
            return self.enqueue(key, slices, total, is_shared);
        }
        if let Ok(mut c) = self.cache.lock() {
            c.hints.insert(key.clone());
            c.tips.remove(&key);
            if c.map.contains_key(&key) {
                enforce_pool(&mut c, &key, self.cap);
                return None;
            }
            if c.tip_jobs.values().any(|k| *k == key) {
                return None;
            }
        }
        let id = self.enqueue_inner(key.clone(), None, slices, total, is_shared);
        if id.is_none() {
            if let Ok(mut c) = self.cache.lock() {
                if !c.map.contains_key(&key) {
                    c.hints.remove(&key);
                }
            }
        }
        id
    }

    /// Whether `key` is resident and a hint key. No LRU bump.
    pub fn is_hint(&self, key: &[TokenId]) -> bool {
        let Ok(c) = self.cache.lock() else { return false };
        c.hints.contains(key) && c.map.contains_key(key)
    }

    /// Shared body of `enqueue` / `enqueue_tip`. A grid enqueue of a key that
    /// is resident as a tip promotes it to a grid key (both are the window
    /// ending at the same position) and returns `None`.
    fn enqueue_inner(
        &self,
        key: Vec<TokenId>,
        owner_len: Option<usize>,
        slices: Vec<(*const u8, usize)>,
        total: usize,
        is_shared: bool,
    ) -> Option<u64> {
        self.sweep_unreachable();
        if let Ok(mut c) = self.cache.lock() {
            if c.map.contains_key(&key) {
                if owner_len.is_none() && c.tips.remove(&key).is_some() {
                    // Promotion: the key is now a resident grid key; keep the grid budget.
                    enforce_pool(&mut c, &key, self.cap);
                }
                return None;
            }
            if c.tips.contains_key(&key) || c.tip_jobs.values().any(|k| *k == key) {
                // In-flight tip job of the same key (possibly already demoted to grid): a grid
                // enqueue turns it into a grid key (it lands as grid when the job publishes);
                // a second tip is a duplicate. Either way no new job is sent.
                if owner_len.is_none() {
                    c.tips.remove(&key);
                }
                return None;
            }
        }
        let tx_guard = self.tx.lock().ok()?;
        let tx = tx_guard.as_ref()?;
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let raw: Vec<RawSlice> = slices
            .into_iter()
            .map(|(ptr, len)| RawSlice { ptr: ptr as usize, len })
            .collect();
        let owned = if is_shared {
            None
        } else {
            let mut buf: Vec<u8> = Vec::with_capacity(total);
            for s in &raw {
                let start = buf.len();
                buf.resize(start + s.len, 0u8);
                if d2h_copy(&mut buf[start..], s.ptr as *const u8) != 0 {
                    tracing::warn!(event = "swa_snapshot_capture_d2h_failed", id);
                    return None;
                }
            }
            Some(buf)
        };
        if let Some(n) = owner_len {
            if let Ok(mut c) = self.cache.lock() {
                // A grid job of the same key may have published while the lock was dropped
                // (d2h copy): the key is resident as grid, so this tip is dropped.
                if !register_tip_job(&mut c, id, &key, n) {
                    return None;
                }
            }
        }
        let job = Job { id, key: key.clone(), slices: raw, total, owned };
        match tx.try_send(job) {
            Ok(()) => Some(id),
            Err(_) => {
                if owner_len.is_some() {
                    if let Ok(mut c) = self.cache.lock() {
                        c.tips.remove(&key);
                        c.tip_jobs.remove(&id);
                    }
                }
                tracing::warn!(event = "swa_snapshot_skipped_backpressure");
                None
            }
        }
    }

    /// `(key.len(), owner_len)` for each resident tip that is a prefix of `path`, plus
    /// `(key.len(), key.len())` for each resident hint key that is a prefix of `path` (a hint key
    /// is a candidate for any request that extends it). No LRU bump.
    pub fn tip_candidates(&self, path: &[TokenId]) -> Vec<(usize, usize)> {
        let Ok(c) = self.cache.lock() else { return Vec::new() };
        let mut out: Vec<(usize, usize)> = c
            .tips
            .iter()
            .filter(|(k, _)| {
                c.map.contains_key(*k)
                    && !c.hints.contains(*k)
                    && path.starts_with(k.as_slice())
            })
            .map(|(k, &owner)| (k.len(), owner))
            .collect();
        out.extend(
            c.hints
                .iter()
                .filter(|k| c.map.contains_key(*k) && path.starts_with(k.as_slice()))
                .map(|k| (k.len(), k.len())),
        );
        out
    }

    /// Block until `id` (an id returned by `enqueue`) has finished capturing.
    /// Returns promptly if the worker already marked it done (or errored —
    /// the worker marks `done` unconditionally, so this never hangs on a
    /// worker-side failure).
    ///
    /// Deliberately does NOT remove `id` from `done` after waiting: one
    /// capture's `window_pages` can span many physical ring slots that all
    /// share the SAME id (`SharedKvBacking::record_swa_spill` records one
    /// entry per physical slot, all pointing at this id), so `gate_and_wait`
    /// legitimately calls this hook multiple times for the same id (e.g. the
    /// session-Drop drain in `session_cache.rs` Change 4b, which sweeps every
    /// physical slot in a band). A "consume on first wait" design would block
    /// the SECOND caller forever, since the worker only marks `done` once.
    /// `done` grows monotonically over the engine's lifetime — acceptable
    /// (one entry per chunk-boundary/finalize capture; ids are u64) and
    /// mirrors `DiskBackingStore::wait_spill_complete`, which has the same
    /// multi-waiter-tolerant shape (the WRITER removes ids, never the waiter).
    pub fn wait_complete(&self, id: u64) {
        let (m, cv) = &*self.done;
        let mut g = m.lock().unwrap();
        while !g.contains(&id) {
            g = cv.wait(g).unwrap();
        }
    }

    /// Whether `key` was evicted and not captured again since (hash set, bounded). No LRU bump.
    pub fn was_evicted(&self, key: &[TokenId]) -> bool {
        let Ok(c) = self.cache.lock() else { return false };
        c.evicted.contains(&key_hash(key))
    }

    /// Counters and resident counts. No LRU bump; default on a poisoned lock.
    pub fn stats(&self) -> SwaSnapshotStats {
        let Ok(c) = self.cache.lock() else { return SwaSnapshotStats::default() };
        let (resident_grid, resident_tip, resident_hint) = resident_counts(&c);
        SwaSnapshotStats {
            captured_grid: c.captured_grid,
            captured_tip: c.captured_tip,
            captured_hint: c.captured_hint,
            evicted_grid: c.evicted_grid,
            evicted_tip: c.evicted_tip,
            evicted_hint: c.evicted_hint,
            released_grid: c.released_grid,
            released_tip: c.released_tip,
            released_hint: c.released_hint,
            resident_grid,
            resident_tip,
            resident_hint,
        }
    }

    /// Look up a resident snapshot for `key` (the exact token path used at
    /// capture). Bumps LRU recency and returns a cheap `Arc` clone.
    pub fn get_for_reuse(&self, key: &[TokenId]) -> Option<Arc<Vec<u8>>> {
        let mut c = self.cache.lock().ok()?;
        c.tick += 1;
        let tick = c.tick;
        let (bytes, t) = c.map.get_mut(key)?;
        *t = tick;
        Some(Arc::clone(bytes))
    }

    /// Pin the resident snapshot of `key` for a reuse decided at admission: until the returned
    /// guard drops (after the restore, or when the request leaves), no eviction or release takes
    /// `key`. Bumps LRU recency like `get_for_reuse`. `None` when `key` is not resident.
    pub fn pin_for_reuse(&self, key: &[TokenId]) -> Option<SwaSnapshotPin> {
        let mut c = self.cache.lock().ok()?;
        c.tick += 1;
        let tick = c.tick;
        let (_, t) = c.map.get_mut(key)?;
        *t = tick;
        *c.pins.entry(key.to_vec()).or_insert(0) += 1;
        Some(SwaSnapshotPin { cache: Arc::clone(&self.cache), key: key.to_vec() })
    }
}

impl Drop for SwaWindowStager {
    fn drop(&mut self) {
        // Drop the sender so the worker's `recv()` returns Err and the loop
        // exits, then join it (mirrors the offload writer's teardown).
        if let Ok(mut g) = self.tx.lock() {
            *g = None;
        }
        if let Ok(mut w) = self.worker.lock() {
            if let Some(handle) = w.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Default resident snapshot cap (exp-9/exp-10 ran 16; 2 lost keys in the
/// admission-to-setup wait). Tunable via `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP`.
pub const DEFAULT_SWA_SNAPSHOT_CAP: usize = 16;

/// Parse the cap from the env value; unset or unparsable gives the default.
pub fn swa_snapshot_cap(env: Option<&str>) -> usize {
    env.and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_SWA_SNAPSHOT_CAP)
}

/// Most resident hint keys inside a grid pool of `grid_cap`: `max(1, grid_cap / 4)`. Hints are
/// part of the pool (grid + hint <= `grid_cap`), so they add nothing to the host-RAM total.
pub fn swa_hint_cap(grid_cap: usize) -> usize {
    (grid_cap / 4).max(1)
}

/// `LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS` (set to `1` by `laiath-api --gemma4-swa-tail-snapshots`):
/// tail snapshots (turn tips, hint keys) are on only for `1`, `true` or `on`; unset or any
/// other value keeps the pre-tail stager (grid keeps the whole cap).
pub fn parse_swa_tail_snapshots(env: Option<&str>) -> bool {
    matches!(env.map(str::trim), Some("1" | "true" | "on"))
}

/// `(grid_cap, tip_cap)` for the resident stager (RV-11#5). `cap` is
/// `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP`; `tip_env` is `LAIATH_GEMMA4_SWA_TIP_CAP`.
/// Tail snapshots off (default): the grid keeps `cap` (no tip is ever captured; tip budget 1
/// unused). On: the tip pool is carved out of `cap` because any request may ask for a
/// tip (`prompt_tail_snapshot`) and the stager is built before a request arrives:
/// default `cap / 4`, clamped to `1..=cap-1`, so the worst-case resident snapshot
/// count stays `cap` (the pre-tip host-RAM total); with `cap == 1` it is `(1, 1)`.
pub fn swa_snapshot_budgets(cap: usize, tip_env: Option<&str>, tails_on: bool) -> (usize, usize) {
    let cap = cap.max(1);
    if !tails_on {
        return (cap, 1);
    }
    if cap == 1 {
        return (1, 1);
    }
    let tip = tip_env
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(cap / 4)
        .clamp(1, cap - 1);
    (cap - tip, tip)
}

/// Logical page count `N` of the SWA window blob at a boundary of `pos` tokens (window pages
/// `[N - min(W, N), N)`), shared by the capture and the restore so both agree on the blob.
/// A page-aligned boundary gives `pos / page` (unchanged). An unaligned boundary (Inkling at
/// `LAIATH_PREFILL_CHUNK_SIZE=16`) gives `ceil(pos / page)` only while that count fits the
/// window, so the window holds the whole history including the partial page (its rows past
/// `pos` are rewritten by the suffix replay before any causal read); past the window the
/// blob would miss rows the first replayed token reads, so the boundary has no window source
/// (`None`: not captured, hence not reuse-eligible). `pos == 0` or `page == 0` gives `None`.
pub fn swa_boundary_blocks(pos: usize, page: usize, window_blocks: usize) -> Option<usize> {
    if pos == 0 || page == 0 {
        return None;
    }
    if pos % page == 0 {
        return Some(pos / page);
    }
    let n = pos.div_ceil(page);
    (n <= window_blocks).then_some(n)
}

/// Grid key cadence of the stager (`SwaWindowStager::enqueue` admits only multiples of it); it
/// must equal the cadence the reuse side looks keys up at. A pure FA/SWA model (Gemma4) reuses at
/// `derive_fa_snap_pos`'s page-rounded chunk step. A GDN hybrid (Inkling-2) reuses only at its
/// stored GDN checkpoints, which sit at every scheduler chunk end, so its cadence is the chunk
/// itself (16 under `LAIATH_PREFILL_CHUNK_SIZE=16`, where the page-rounded step 64 rejected every
/// key of a short prompt).
pub fn swa_stager_boundary_step(sched_chunk: usize, page: usize, gdn_checkpoint_cadence: bool) -> usize {
    let chunk = sched_chunk.max(1);
    if gdn_checkpoint_cadence {
        return chunk;
    }
    let page = page.max(1);
    (chunk / page).max(1) * page
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn swa_stager_boundary_step_matches_reuse_cadence() {
        // FA-only (Gemma4): page-rounded chunk step, as derive_fa_snap_pos.
        assert_eq!(swa_stager_boundary_step(4096, 64, false), 4096);
        assert_eq!(swa_stager_boundary_step(16, 64, false), 64);
        assert_eq!(swa_stager_boundary_step(100, 64, false), 64);
        // GDN hybrid (Inkling-2): the chunk end itself.
        assert_eq!(swa_stager_boundary_step(16, 64, true), 16);
        assert_eq!(swa_stager_boundary_step(512, 64, true), 512);
        assert_eq!(swa_stager_boundary_step(100, 64, true), 100);
        // Negative control: the pre-fix step for Inkling chunk 16 rejected keys 16 and 32.
        let old = swa_stager_boundary_step(16, 64, false);
        assert!(16 % old != 0 && 32 % old != 0);
        let new = swa_stager_boundary_step(16, 64, true);
        assert!(16 % new == 0 && 32 % new == 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn swa_boundary_blocks_aligned_unaligned_window() {
        // Aligned: legacy floor, at any depth.
        assert_eq!(swa_boundary_blocks(64, 64, 16), Some(1));
        assert_eq!(swa_boundary_blocks(1024, 64, 16), Some(16));
        assert_eq!(swa_boundary_blocks(4096, 64, 16), Some(64));
        // Unaligned inside the window: ceil, so the partial page is captured (V05h chunk 16).
        assert_eq!(swa_boundary_blocks(16, 64, 16), Some(1));
        assert_eq!(swa_boundary_blocks(80, 64, 16), Some(2));
        assert_eq!(swa_boundary_blocks(1008, 64, 16), Some(16));
        // Negative control: the old floor gave 0 (no capture) at 16 and dropped rows 64..79 at 80.
        assert_ne!(swa_boundary_blocks(16, 64, 16), Some(16 / 64));
        assert_ne!(swa_boundary_blocks(80, 64, 16), Some(80 / 64));
        // Unaligned past the window: no window source.
        assert_eq!(swa_boundary_blocks(1040, 64, 16), None);
        assert_eq!(swa_boundary_blocks(4100, 64, 16), None);
        // Degenerate inputs.
        assert_eq!(swa_boundary_blocks(0, 64, 16), None);
        assert_eq!(swa_boundary_blocks(16, 0, 16), None);
    }

    // NOTE: the returned `(*const u8, usize)` pairs borrow `bufs`' storage —
    // `bufs` MUST outlive every `enqueue`/worker-read that consumes the
    // returned slices (mirrors the real USM-slice contract: the caller must
    // keep the backing memory alive until the async worker has read it).
    fn owned_slices(bufs: &[Vec<u8>]) -> (Vec<(*const u8, usize)>, usize) {
        let slices: Vec<(*const u8, usize)> =
            bufs.iter().map(|b| (b.as_ptr(), b.len())).collect();
        let total: usize = bufs.iter().map(|b| b.len()).sum();
        (slices, total)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn swa_snapshot_cap_default_is_16() {
        assert_eq!(swa_snapshot_cap(None), 16);
        assert_eq!(swa_snapshot_cap(Some("4")), 4);
        assert_eq!(swa_snapshot_cap(Some("x")), 16);
        assert_eq!(swa_snapshot_cap(Some("")), 16);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rv11_tip_budget_rows() {
        // Budgets keep the pre-tip total `cap` (RV-11#5).
        assert_eq!(swa_snapshot_budgets(16, None, true), (12, 4));
        assert_eq!(swa_snapshot_budgets(16, Some("6"), true), (10, 6));
        assert_eq!(swa_snapshot_budgets(16, Some("99"), true), (1, 15));
        assert_eq!(swa_snapshot_budgets(16, Some("0"), true), (15, 1));
        assert_eq!(swa_snapshot_budgets(2, None, true), (1, 1));
        assert_eq!(swa_snapshot_budgets(1, None, true), (1, 1));
        for (cap, env) in [(16, None), (8, Some("3")), (3, None)] {
            let (g, t) = swa_snapshot_budgets(cap, env, true);
            assert_eq!(g + t, cap, "cap {cap} env {env:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn v18_tail_snapshots_default_off_and_opt_in_rows() {
        // Flag parse: unset / other values keep tail snapshots off (default caller = base).
        for off in [None, Some("0"), Some(""), Some("false"), Some("yes")] {
            assert!(!parse_swa_tail_snapshots(off), "{off:?}");
        }
        for on in ["1", "true", "on", " 1 "] {
            assert!(parse_swa_tail_snapshots(Some(on)), "{on:?}");
        }
        // (a) Default (flag off): grid cap 16, no tip / hint carve-out; the 16 newest grid keys
        // stay resident (V18: the 13th-newest key of a no-field caller survives).
        assert_eq!(swa_snapshot_budgets(16, None, false), (16, 1));
        assert_eq!(swa_snapshot_budgets(16, Some("6"), false), (16, 1));
        let st = SwaWindowStager::with_budgets(16, 1, 2048, false);
        assert!(!st.tail_snapshots_on());
        for tag in 0..16u32 {
            put_grid(&st, tkey(tag, 2048));
        }
        let s = st.stats();
        assert_eq!((s.resident_grid, s.evicted_grid), (16, 0));
        assert!(resident(&st, &tkey(0, 2048)), "oldest of 16 kept");
        put_grid(&st, tkey(16, 2048));
        assert_eq!(st.stats().evicted_grid, 1);
        assert!(!resident(&st, &tkey(0, 2048)), "plain LRU at 17");
        // No tip is captured; a hint is a plain grid enqueue (off-grid dropped, no hint flag).
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue_tip(tkey(50, 2112), 2200, slices, total, true).is_none());
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue_hint(tkey(51, 2112), slices, total, true).is_none());
        let (slices, total) = owned_slices(&bufs);
        let id = st.enqueue_hint(tkey(52, 2048), slices, total, true).expect("grid-aligned hint");
        st.wait_complete(id);
        assert!(resident(&st, &tkey(52, 2048)) && !st.is_hint(&tkey(52, 2048)));
        let s = st.stats();
        assert_eq!((s.resident_tip, s.resident_hint, s.resident_grid), (0, 0, 16));
        assert!(st.tip_candidates(&tkey(52, 4096)).is_empty());

        // (b) Flag on: grid 12 / hint 3 / tip 4 out of cap 16 (the PR budgets).
        let (g, t) = swa_snapshot_budgets(16, None, true);
        assert_eq!((g, swa_hint_cap(g), t), (12, 3, 4));
        let st = SwaWindowStager::with_budgets(g, t, 2048, true);
        assert!(st.tail_snapshots_on());
        for tag in 0..13u32 {
            put_grid(&st, tkey(tag, 2048));
        }
        let s = st.stats();
        assert_eq!((s.resident_grid, s.evicted_grid), (12, 1));
        assert!(!resident(&st, &tkey(0, 2048)), "13th insert evicts at grid 12");
        put_tip(&st, tkey(60, 2112), 2200);
        assert_eq!(st.stats().resident_tip, 1);
    }

    #[test]
    fn enqueue_duplicate_key_returns_none() {
        let stager = SwaWindowStager::new(2, 1);
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue(vec![1, 2, 3], slices, total, true).expect("first enqueue");
        stager.wait_complete(id);
        // A second enqueue for the SAME key is idempotent — key already cached.
        let (slices2, total2) = owned_slices(&bufs);
        assert!(stager.enqueue(vec![1, 2, 3], slices2, total2, true).is_none());
    }

    #[test]
    fn wait_complete_does_not_hang_on_length_mismatch() {
        let stager = SwaWindowStager::new(2, 1);
        let bufs = vec![vec![9u8; 4]];
        let (slices, _) = owned_slices(&bufs);
        // Deliberately wrong `total` — worker logs a warning, skips the cache
        // insert, but still marks `done` so this test can't hang.
        let id = stager.enqueue(vec![7, 7], slices, 999, true).expect("enqueue");
        stager.wait_complete(id);
        assert!(stager.get_for_reuse(&[7, 7]).is_none());
    }

    #[test]
    fn lru_eviction_at_cap_one_drops_older_key() {
        let stager = SwaWindowStager::new(1, 1);
        let bufs1 = vec![vec![1u8, 2]];
        let (s1, t1) = owned_slices(&bufs1);
        let id1 = stager.enqueue(vec![1], s1, t1, true).expect("enqueue 1");
        stager.wait_complete(id1);
        assert!(stager.get_for_reuse(&[1]).is_some());

        let bufs2 = vec![vec![3u8, 4]];
        let (s2, t2) = owned_slices(&bufs2);
        let id2 = stager.enqueue(vec![2], s2, t2, true).expect("enqueue 2");
        stager.wait_complete(id2);

        // cap=1: inserting key 2 must evict key 1 (the only other entry).
        assert!(stager.get_for_reuse(&[1]).is_none());
        assert!(stager.get_for_reuse(&[2]).is_some());
    }

    #[test]
    fn round_trip_bytes_match_captured_slices() {
        let stager = SwaWindowStager::new(2, 1);
        let bufs = vec![vec![10u8, 11, 12], vec![20u8, 21]];
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue(vec![5, 6], slices, total, true).expect("enqueue");
        stager.wait_complete(id);
        let got = stager.get_for_reuse(&[5, 6]).expect("resident snapshot");
        let mut want = bufs[0].clone();
        want.extend_from_slice(&bufs[1]);
        assert_eq!(*got, want);
    }

    /// Discrete-GPU path (`is_shared == false`): `enqueue` copies the bytes on
    /// the caller thread, so the worker never submits to the compute queue.
    /// Overwriting the source right after `enqueue` returns must not change
    /// the snapshot. Non-sycl only: `d2h_copy` is then a host memcpy.
    #[cfg(not(feature = "sycl"))]
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn discrete_enqueue_copies_on_caller_thread() {
        let stager = SwaWindowStager::new(2, 1);
        let mut bufs = vec![vec![1u8, 2, 3], vec![4u8, 5]];
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue(vec![9, 9], slices, total, false).expect("enqueue");
        for b in bufs.iter_mut() {
            b.iter_mut().for_each(|x| *x = 0xEE);
        }
        stager.wait_complete(id);
        let got = stager.get_for_reuse(&[9, 9]).expect("resident snapshot");
        assert_eq!(*got, vec![1u8, 2, 3, 4, 5]);
    }

    #[test]
    fn enqueue_rejects_non_boundary_aligned_key_length() {
        // cap=1 so the rejection also has to prove it did not evict the one
        // reachable boundary already resident (the reason for the filter).
        let stager = SwaWindowStager::new(1, 2048);
        let bufs = vec![vec![0u8; 4]];

        // Length 2048 IS a multiple of boundary_step=2048 → admitted.
        let key_aligned: Vec<TokenId> = (0..2048u32).collect();
        let (slices, total) = owned_slices(&bufs);
        let id = stager
            .enqueue(key_aligned.clone(), slices, total, true)
            .expect("aligned key should be admitted");
        stager.wait_complete(id);
        assert!(stager.get_for_reuse(&key_aligned).is_some());

        // Length 4097 is not a multiple of boundary_step → rejected, and the
        // resident aligned boundary survives.
        let key_unaligned: Vec<TokenId> = (0..4097u32).collect();
        let (slices2, total2) = owned_slices(&bufs);
        assert!(stager.enqueue(key_unaligned.clone(), slices2, total2, true).is_none());
        assert!(stager.get_for_reuse(&key_unaligned).is_none());
        assert!(stager.get_for_reuse(&key_aligned).is_some());
    }

    // ===== t308: turn tips =====

    /// Key of `len` tokens; keys with the same `tag` are prefixes of each other.
    fn tkey(tag: u32, len: usize) -> Vec<TokenId> {
        (0..len as u32).map(|i| if i == 0 { tag } else { i }).collect()
    }

    fn put_grid(stager: &SwaWindowStager, key: Vec<TokenId>) {
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue(key, slices, total, true).expect("grid enqueue");
        stager.wait_complete(id);
    }

    fn put_tip(stager: &SwaWindowStager, key: Vec<TokenId>, owner: usize) {
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue_tip(key, owner, slices, total, true).expect("tip enqueue");
        stager.wait_complete(id);
    }

    /// Put one tip per `(tag, len)` in order; each tip's owner length is `len + 5`.
    fn put_tip_run(stager: &SwaWindowStager, run: &[(u32, usize)]) {
        for &(tag, len) in run {
            put_tip(stager, tkey(tag, len), len + 5);
        }
    }

    /// Residency without an LRU bump.
    fn resident(stager: &SwaWindowStager, key: &[TokenId]) -> bool {
        stager.cache.lock().unwrap().map.contains_key(key)
    }

    fn is_tip(stager: &SwaWindowStager, key: &[TokenId]) -> bool {
        stager.cache.lock().unwrap().tips.contains_key(key)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tip_enqueue_admits_off_grid_key() {
        let stager = SwaWindowStager::new(4, 2048);
        let key = tkey(1, 2112);
        let bufs = vec![vec![5u8, 6, 7, 8]];
        let (slices, total) = owned_slices(&bufs);
        assert!(stager.enqueue(key.clone(), slices, total, true).is_none());
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue_tip(key.clone(), 2200, slices, total, true).expect("tip admitted");
        stager.wait_complete(id);
        assert_eq!(*stager.get_for_reuse(&key).expect("resident"), vec![5u8, 6, 7, 8]);
        let mut path = key.clone();
        path.extend(10_000..10_000 + 888u32);
        assert_eq!(path.len(), 3000);
        assert_eq!(stager.tip_candidates(&path), vec![(2112usize, 2200usize)]);
        let mut diverged = path.clone();
        diverged[10] = 999_999;
        assert!(stager.tip_candidates(&diverged).is_empty());
        // Duplicate: None, tips unchanged.
        let (slices, total) = owned_slices(&bufs);
        assert!(stager.enqueue_tip(key.clone(), 2999, slices, total, true).is_none());
        assert_eq!(stager.tip_candidates(&path), vec![(2112usize, 2200usize)]);
    }

    /// Every `(tag, len)` key is resident (or, with `want == false`, absent).
    fn assert_resident_all(stager: &SwaWindowStager, keys: &[(u32, usize)], want: bool) {
        for &(tag, len) in keys {
            assert_eq!(resident(stager, &tkey(tag, len)), want, "key ({tag}, {len}) residency");
        }
    }

    /// Every `(tag, len)` key is (or, with `want == false`, is not) a tip.
    fn assert_tip_all(stager: &SwaWindowStager, keys: &[(u32, usize)], want: bool) {
        for &(tag, len) in keys {
            assert_eq!(is_tip(stager, &tkey(tag, len)), want, "key ({tag}, {len}) tip flag");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tip_eviction_rows() {
        // (a) no superseded tip: the oldest other tip goes, grid key stays.
        let st = SwaWindowStager::with_tip_cap(1, 2, 1);
        put_grid(&st, tkey(1, 10));
        put_tip_run(&st, &[(2, 20), (3, 30), (4, 40)]);
        assert_resident_all(&st, &[(1, 10), (3, 30), (4, 40)], true);
        assert_resident_all(&st, &[(2, 20)], false);
        assert_tip_all(&st, &[(2, 20)], false);

        // (b) a superseded tip goes before an older live tip.
        let st = SwaWindowStager::with_tip_cap(1, 3, 1);
        put_tip(&st, tkey(3, 30), 35); // oldest, live
        put_tip(&st, tkey(2, 20), 25); // superseded by the next one
        put_tip(&st, tkey(2, 40), 45);
        put_tip(&st, tkey(4, 50), 55); // over cap
        assert!(resident(&st, &tkey(3, 30)), "older live tip must survive");
        assert!(!resident(&st, &tkey(2, 20)), "superseded tip goes first");
        assert_resident_all(&st, &[(2, 40), (4, 50)], true);

        // (c) RV-4: a tip next to a full grid set stays resident (own budget).
        let st = SwaWindowStager::with_tip_cap(1, 1, 1);
        put_grid(&st, tkey(1, 10));
        put_tip(&st, tkey(2, 20), 25);
        assert_resident_all(&st, &[(1, 10), (2, 20)], true);
        assert_tip_all(&st, &[(2, 20)], true);
        assert_eq!(st.tip_candidates(&tkey(2, 30)), vec![(20usize, 25usize)]);

        // (d) RV-4: a grid insert over cap evicts the oldest grid key, never a tip.
        let st = SwaWindowStager::with_tip_cap(1, 1, 1);
        put_grid(&st, tkey(1, 10));
        put_tip(&st, tkey(2, 20), 25);
        put_grid(&st, tkey(5, 50));
        assert_resident_all(&st, &[(1, 10)], false);
        assert_resident_all(&st, &[(5, 50), (2, 20)], true);
        assert_tip_all(&st, &[(2, 20)], true);

        // (e) an in-flight tip (in `tips`, not yet in `map`) is never picked.
        let st = SwaWindowStager::with_tip_cap(2, 1, 1);
        put_tip(&st, tkey(2, 20), 25);
        st.cache.lock().unwrap().tips.insert(tkey(9, 5), 7);
        put_tip(&st, tkey(3, 30), 35);
        assert!(!resident(&st, &tkey(2, 20)), "resident tip is the victim");
        assert!(resident(&st, &tkey(3, 30)));
        assert!(is_tip(&st, &tkey(9, 5)), "in-flight tip untouched");

        // (f) a grid enqueue of a resident tip key promotes it to a grid key.
        let st = SwaWindowStager::with_tip_cap(3, 2, 1);
        put_tip(&st, tkey(2, 20), 25);
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue(tkey(2, 20), slices, total, true).is_none());
        assert_tip_all(&st, &[(2, 20)], false);
        assert_resident_all(&st, &[(2, 20)], true);
        assert!(st.tip_candidates(&tkey(2, 30)).is_empty());
        put_tip_run(&st, &[(3, 30), (4, 40), (6, 60)]); // over cap: oldest other tip (3,30) goes
        assert!(resident(&st, &tkey(2, 20)), "promoted key survives a tip insert");
        assert!(!resident(&st, &tkey(3, 30)));

        // (g) a tip whose length is a multiple of 2048 is a tip until promoted.
        let st = SwaWindowStager::with_tip_cap(2, 1, 2048);
        put_tip(&st, tkey(2, 4096), 4100);
        assert!(is_tip(&st, &tkey(2, 4096)));
        put_grid(&st, tkey(1, 2048));
        put_tip(&st, tkey(7, 2112), 2200); // over tip cap: oldest tip (2,4096) goes
        put_grid(&st, tkey(8, 6144));
        assert!(!resident(&st, &tkey(2, 4096)));
        assert_resident_all(&st, &[(1, 2048), (8, 6144)], true);

        // (h) a tip job with the wrong byte length leaves no `tips` entry, and a
        // later grid enqueue of that key is a grid key.
        let st = SwaWindowStager::with_tip_cap(3, 2, 1);
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, _) = owned_slices(&bufs);
        let id = st.enqueue_tip(tkey(2, 20), 25, slices, 999, true).expect("enqueued");
        st.wait_complete(id);
        assert_tip_all(&st, &[(2, 20)], false);
        assert_resident_all(&st, &[(2, 20)], false);
        put_grid(&st, tkey(2, 20));
        put_tip_run(&st, &[(3, 30), (4, 40), (6, 60)]); // over cap
        assert!(resident(&st, &tkey(2, 20)), "grid key survives a tip insert");
    }


    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn grid_insert_never_evicts_tip_and_deepest_grid_survives() {
        let st = SwaWindowStager::new(3, 2048);
        let p = tkey(1, 8192);
        put_tip(&st, p[..4160].to_vec(), 4200);
        put_grid(&st, p[..2048].to_vec());
        put_grid(&st, p[..4096].to_vec());
        put_grid(&st, tkey(2, 2048));
        put_grid(&st, tkey(3, 2048)); // 4 grid keys over cap 3: P[..2048] is LRU-oldest unprotected
        assert!(resident(&st, &p[..4096]), "deepest grid prefix of the tip survives");
        assert!(!resident(&st, &p[..2048]), "the shallower prefix goes");
        assert!(resident(&st, &p[..4160]) && is_tip(&st, &p[..4160]));
        assert!(resident(&st, &tkey(2, 2048)) && resident(&st, &tkey(3, 2048)));
        // every remaining grid key protected-or-new: plain LRU applies (a second tip protects tag 2).
        put_tip(&st, tkey(2, 2112), 2200);
        put_tip(&st, tkey(3, 2112), 2200);
        put_grid(&st, tkey(4, 2048));
        // grid keys: P4096 (tip P), tkey2 (tip), tkey3 (tip) all protected, tkey4 is new: fallback LRU
        // picks the oldest non-new key.
        assert!(!resident(&st, &p[..4096]));
        assert!(resident(&st, &tkey(4, 2048)));
        assert!(resident(&st, &p[..4160]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn snap_repro_order_at_default_cap() {
        // Tips-on default budgets of cap 16: grid pool 12 + tips 4.
        let st = SwaWindowStager::with_tip_cap(12, 4, 2048);
        let total_resident = |st: &SwaWindowStager| {
            let s = st.stats();
            s.resident_grid + s.resident_tip + s.resident_hint
        };
        let shared = tkey(1, 8000);
        let mut paths: Vec<Vec<TokenId>> = Vec::new();
        for s in 0..4u32 {
            let mut p = shared.clone();
            p.extend((0..16000u32).map(|i| 1_000_000 * (s + 1) + i));
            paths.push(p);
        }
        let mut prev_tip: Vec<Option<Vec<TokenId>>> = vec![None; 4];
        for turn in 1..=3usize {
            for s in 0..4usize {
                let mut path = paths[s].clone();
                path.extend((0..300 * (turn as u32 - 1)).map(|i| 9_000_000 + 10_000 * s as u32 + i));
                let aligned = path.len() / 64 * 64;
                if turn > 1 {
                    let want = prev_tip[s].as_ref().unwrap();
                    assert!(
                        st.tip_candidates(&path).iter().any(|&(l, _)| l == want.len()),
                        "turn {turn} session {s}: previous tip missing"
                    );
                }
                for g in (1..).map(|i| 2048 * i).take_while(|&g| g <= aligned) {
                    let _ = st.get_for_reuse(&path[..g]);
                }
                if turn == 1 {
                    for g in (1..).map(|i| 2048 * i).take_while(|&g| g < path.len()) {
                        let bufs = vec![vec![1u8, 2, 3, 4]];
                        let (slices, total) = owned_slices(&bufs);
                        if let Some(id) = st.enqueue(path[..g].to_vec(), slices, total, true) {
                            st.wait_complete(id);
                        }
                        assert!(total_resident(&st) <= 16);
                    }
                }
                let tip = path[..aligned].to_vec();
                let bufs = vec![vec![1u8, 2, 3, 4]];
                let (slices, total) = owned_slices(&bufs);
                if let Some(id) = st.enqueue_tip(tip.clone(), path.len(), slices, total, true) {
                    st.wait_complete(id);
                }
                assert!(total_resident(&st) <= 16);
                prev_tip[s] = Some(tip);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn eviction_cause_and_counters() {
        let st = SwaWindowStager::new(1, 1);
        assert!(!st.was_evicted(&tkey(1, 10)));
        put_grid(&st, tkey(1, 10));
        put_grid(&st, tkey(2, 10)); // evicts (1,10)
        assert!(st.was_evicted(&tkey(1, 10)));
        assert!(!st.was_evicted(&tkey(2, 10)));
        assert!(!st.was_evicted(&tkey(3, 10)), "never inserted");
        put_tip(&st, tkey(4, 20), 25);
        let s = st.stats();
        assert_eq!((s.captured_grid, s.captured_tip), (2, 1));
        assert_eq!((s.evicted_grid, s.evicted_tip), (1, 0));
        assert_eq!((s.resident_grid, s.resident_tip), (1, 1));
        put_grid(&st, tkey(1, 10)); // re-capture clears the evicted mark, evicts (2,10)
        assert!(!st.was_evicted(&tkey(1, 10)));
        assert!(st.was_evicted(&tkey(2, 10)));
        let s = st.stats();
        assert_eq!((s.captured_grid, s.evicted_grid, s.resident_grid), (3, 2, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rv4_tip_survives_full_grid_set() {
        // RV-4 repro (check-findings.md:54): grid keys 2048 and 4096 fill cap 2, then a
        // 4160 tip lands; it must stay resident (it was evicted at publish before).
        let st = SwaWindowStager::new(2, 2048);
        let path = tkey(1, 5000);
        put_grid(&st, path[..2048].to_vec());
        put_grid(&st, path[..4096].to_vec());
        put_tip(&st, path[..4160].to_vec(), 4200);
        assert_eq!(st.tip_candidates(&path), vec![(4160usize, 4200usize)]);
        assert!(resident(&st, &path[..2048]) && resident(&st, &path[..4096]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tips_never_change_grid_set_agentx() {
        let with_tips = SwaWindowStager::new(16, 2048);
        let twin = SwaWindowStager::new(16, 2048);
        let shared = tkey(1, 49152);
        for i in 1..=24usize {
            put_grid(&with_tips, shared[..2048 * i].to_vec());
            put_grid(&twin, shared[..2048 * i].to_vec());
        }
        let grid_set = |st: &SwaWindowStager| -> std::collections::BTreeSet<usize> {
            let c = st.cache.lock().unwrap();
            c.map.keys().filter(|k| !c.tips.contains_key(*k)).map(|k| k.len()).collect()
        };
        let deepest_shared = |st: &SwaWindowStager| -> Option<usize> {
            (1..=24usize).rev().map(|i| 2048 * i).find(|&l| resident(st, &shared[..l]))
        };
        // Eligibility walk: every resident grid key within `aligned`, ascending.
        let walk = |st: &SwaWindowStager, aligned: usize| {
            for i in 1..=24usize {
                if 2048 * i <= aligned {
                    let _ = st.get_for_reuse(&shared[..2048 * i]);
                }
            }
        };
        let agent_path = |a: u32, own: usize| -> Vec<TokenId> {
            let mut p = shared.clone();
            p.extend((0..own as u32).map(|i| 1_000_000 + a * 10_000 + i));
            p
        };
        let mut counts = [0usize; 13];
        let mut prev_tip: [Option<Vec<TokenId>>; 13] = Default::default();
        let mut n_req = 0usize;
        for step in 0..20usize {
            for a in [(2 * step) % 12, (2 * step + 1) % 12] {
                let own = (1000 + 500 * counts[a]).min(3000);
                counts[a] += 1;
                let path = agent_path(a as u32, own);
                let aligned = path.len() / 64 * 64;
                walk(&with_tips, aligned);
                walk(&twin, aligned);
                if let Some(t) = &prev_tip[a] {
                    let _ = with_tips.get_for_reuse(t);
                }
                let tip = path[..aligned].to_vec();
                let bufs = vec![vec![1u8, 2, 3, 4]];
                let (slices, total) = owned_slices(&bufs);
                if let Some(id) = with_tips.enqueue_tip(tip.clone(), path.len(), slices, total, true) {
                    with_tips.wait_complete(id);
                }
                prev_tip[a] = Some(tip);
                n_req += 1;
                assert_eq!(grid_set(&with_tips), grid_set(&twin), "request {n_req}");
                if n_req == 8 {
                    // A NEW sub-agent arrives after 8 tip-only requests.
                    let np = agent_path(99, 1500);
                    let al = np.len() / 64 * 64;
                    walk(&with_tips, al);
                    walk(&twin, al);
                    assert_eq!(deepest_shared(&with_tips), deepest_shared(&twin));
                    assert!(deepest_shared(&twin).is_some());
                }
            }
        }
        assert_eq!(n_req, 40);
        assert_eq!(deepest_shared(&with_tips), deepest_shared(&twin));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tips_survive_uid0078_order() {
        let parents: [i32; 27] = [
            -1, -1, 1, 2, -1, -1, -1, 4, 5, 7, 6, 8, 9, 10, 11, 13, 12, 14, 16, 15, 19, 3, 21,
            22, 23, 24, 25,
        ];
        let st = SwaWindowStager::new(16, 2048);
        let mut paths: Vec<Vec<TokenId>> = Vec::new();
        let sub_agent_prefix: Vec<TokenId> = (5_000_000..5_000_000 + 1476u32).collect();
        for (j, &par) in parents.iter().enumerate() {
            let base = 100_000 * (j as u32 + 1);
            let mut path: Vec<TokenId> = if par >= 0 {
                paths[par as usize].clone()
            } else if (4..=6).contains(&j) {
                sub_agent_prefix.clone()
            } else {
                Vec::new()
            };
            let add = if par >= 0 { 300 + 64 * (j % 3) } else { 2500 };
            let have = path.len();
            path.extend((0..(add.max(2500usize.saturating_sub(have)) as u32)).map(|i| base + i));
            if j == 1 {
                // The one grid key: 2048 tokens of the main path.
                put_grid(&st, path[..2048].to_vec());
            }
            // Eligibility walk over everything resident on this path.
            let resident_keys: Vec<Vec<TokenId>> =
                st.cache.lock().unwrap().map.keys().cloned().collect();
            for k in resident_keys {
                if path.starts_with(&k) {
                    let _ = st.get_for_reuse(&k);
                }
            }
            if par >= 0 {
                let parent_tip = paths[par as usize].len() / 64 * 64;
                let cands = st.tip_candidates(&path);
                assert!(
                    cands.iter().any(|&(l, o)| l == parent_tip && o == paths[par as usize].len()),
                    "request {j}: parent {par} tip {parent_tip} not resident ({cands:?})"
                );
            }
            let tip = path[..path.len() / 64 * 64].to_vec();
            put_tip(&st, tip, path.len());
            paths.push(path);
        }
        assert!(resident(&st, &paths[1][..2048]), "grid key never evicted by tips");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tip_grid_same_key_orders() {
        let k = tkey(1, 64);
        let buf = || vec![1u8, 2, 3, 4];
        // (a) grid job publishes while a tip of the same key is in flight, then the tip job.
        let mut g = SnapshotCache::default();
        g.tips.insert(k.clone(), 70);
        g.tip_jobs.insert(2, k.clone());
        publish(&mut g, 1, k.clone(), buf(), 8);
        assert!(g.map.contains_key(&k) && !g.tips.contains_key(&k), "grid job lands as grid");
        publish(&mut g, 2, k.clone(), buf(), 8);
        assert!(g.map.contains_key(&k) && !g.tips.contains_key(&k), "tip job after grid stays grid");
        // (b) grid enqueue while the tip is in flight: no second job, key becomes grid.
        let st = SwaWindowStager::new(3, 1);
        {
            let mut c = st.cache.lock().unwrap();
            c.tips.insert(k.clone(), 70);
            c.tip_jobs.insert(9999, k.clone());
        }
        let bufs = vec![buf()];
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue(k.clone(), slices, total, true).is_none());
        assert!(!is_tip(&st, &k), "in-flight tip key promoted to grid");
        {
            let mut c = st.cache.lock().unwrap();
            publish(&mut c, 9999, k.clone(), buf(), 3);
        }
        assert!(resident(&st, &k) && !is_tip(&st, &k));
        for tag in 2..5u32 {
            put_tip(&st, tkey(tag, 33), 40);
        }
        assert!(resident(&st, &k), "grid key survives three tip inserts over cap");
        // (c) a failed grid job leaves an in-flight tip's entry; a failed tip job drops it.
        let mut f = SnapshotCache::default();
        f.tips.insert(k.clone(), 70);
        f.tip_jobs.insert(5, k.clone());
        fail_job(&mut f, 4, &k);
        assert!(f.tips.contains_key(&k), "failed grid job keeps the tip entry");
        fail_job(&mut f, 5, &k);
        assert!(!f.tips.contains_key(&k), "failed tip job drops the tip entry");
        // (d) control: a tip job alone lands as a tip.
        let mut d = SnapshotCache::default();
        d.tips.insert(k.clone(), 70);
        d.tip_jobs.insert(7, k.clone());
        publish(&mut d, 7, k.clone(), buf(), 8);
        assert!(d.map.contains_key(&k) && d.tips.contains_key(&k), "tip job alone lands as tip");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tip_demoted_inflight_stays_grid() {
        let k = tkey(1, 64);
        let buf = || vec![1u8, 2, 3, 4];
        let bufs = vec![buf()];
        let st = SwaWindowStager::new(3, 1);
        {
            let mut c = st.cache.lock().unwrap();
            c.tips.insert(k.clone(), 70);
            c.tip_jobs.insert(9999, k.clone());
        }
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue(k.clone(), slices, total, true).is_none());
        assert!(!is_tip(&st, &k), "grid enqueue demotes the in-flight tip");
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue_tip(k.clone(), 70, slices, total, true).is_none(), "tip of demoted in-flight key is a duplicate");
        assert!(!is_tip(&st, &k), "tips still lacks K");
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue(k.clone(), slices, total, true).is_none(), "no second grid job");
        {
            let mut c = st.cache.lock().unwrap();
            publish(&mut c, 9999, k.clone(), buf(), 3);
            assert!(c.tip_jobs.is_empty());
        }
        assert!(resident(&st, &k) && !is_tip(&st, &k));
        for tag in 2..5u32 {
            put_tip(&st, tkey(tag, 33), 40);
        }
        assert!(resident(&st, &k), "K stays grid over three tip inserts over cap");
        // control: with no in-flight job a tip enqueue still sends a job.
        let k2 = tkey(7, 33);
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue_tip(k2, 40, slices, total, true).is_some());
        // publish owns the tick.
        let mut t = SnapshotCache::default();
        publish(&mut t, 1, k.clone(), buf(), 8);
        assert_eq!(t.tick, 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tip_register_rechecks_resident() {
        let k = tkey(1, 64);
        // (a) K resident as grid: registration is refused and changes nothing.
        let mut c = SnapshotCache::default();
        publish(&mut c, 1, k.clone(), vec![1u8, 2, 3, 4], 8);
        assert!(!register_tip_job(&mut c, 2, &k, 70));
        assert!(c.tips.is_empty() && c.tip_jobs.is_empty());
        assert!(c.map.contains_key(&k) && !c.tips.contains_key(&k));
        // (b) control: K absent registers.
        let mut c2 = SnapshotCache::default();
        assert!(register_tip_job(&mut c2, 2, &k, 70));
        assert_eq!(c2.tips.get(&k), Some(&70));
        assert_eq!(c2.tip_jobs.get(&2), Some(&k));
        // (c) RT-206: a failed demoted tip job leaves K in no table; the next enqueue sends.
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let st = SwaWindowStager::new(3, 1);
        {
            let mut c = st.cache.lock().unwrap();
            c.tips.insert(k.clone(), 70);
            c.tip_jobs.insert(9999, k.clone());
        }
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue(k.clone(), slices, total, true).is_none());
        {
            let mut c = st.cache.lock().unwrap();
            fail_job(&mut c, 9999, &k);
            assert!(!c.map.contains_key(&k) && !c.tips.contains_key(&k) && c.tip_jobs.is_empty());
        }
        let (slices, total) = owned_slices(&bufs);
        let id = st.enqueue(k.clone(), slices, total, true).expect("job sent after fail_job");
        st.wait_complete(id);
        assert!(resident(&st, &k) && !is_tip(&st, &k));
        // (d) RT-207: one capture, one tick.
        let st2 = SwaWindowStager::new(3, 1);
        put_grid(&st2, k.clone());
        assert_eq!(st2.cache.lock().unwrap().tick, 1);
    }

    type Present = Arc<Mutex<HashSet<Vec<TokenId>>>>;

    fn with_probe(st: &SwaWindowStager, present: &Present) {
        let p = Arc::clone(present);
        st.set_reach_probe(Box::new(move |k| p.lock().unwrap().contains(k)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn released_when_path_vanishes() {
        let st = SwaWindowStager::new(16, 1);
        let present: Present = Arc::new(Mutex::new(HashSet::new()));
        with_probe(&st, &present);
        present.lock().unwrap().insert(tkey(1, 10));
        present.lock().unwrap().insert(tkey(2, 20));
        put_grid(&st, tkey(1, 10));
        put_tip(&st, tkey(2, 20), 25);
        st.sweep_unreachable();
        present.lock().unwrap().remove(&tkey(2, 20));
        st.sweep_unreachable();
        assert!(!resident(&st, &tkey(2, 20)));
        assert!(resident(&st, &tkey(1, 10)));
        let s = st.stats();
        assert_eq!(s.released_tip, 1);
        assert_eq!(s.released_grid, 0);
        assert_eq!(s.evicted_tip, 0);
        assert!(st.was_evicted(&tkey(2, 20)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn unanchored_key_is_kept() {
        let st = SwaWindowStager::new(16, 1);
        let present: Present = Arc::new(Mutex::new(HashSet::new()));
        with_probe(&st, &present);
        put_grid(&st, tkey(3, 10));
        st.sweep_unreachable();
        st.sweep_unreachable();
        assert!(resident(&st, &tkey(3, 10)));
        assert_eq!(st.stats().released_grid, 0);
        present.lock().unwrap().insert(tkey(3, 10));
        st.sweep_unreachable();
        present.lock().unwrap().remove(&tkey(3, 10));
        st.sweep_unreachable();
        assert!(!resident(&st, &tkey(3, 10)));
        assert_eq!(st.stats().released_grid, 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inserted_and_evicted_between_sweeps_is_kept() {
        // Documented limit: a path inserted and evicted between two sweeps is never anchored,
        // so its snapshot is released only when later anchored or evicted by count.
        let st = SwaWindowStager::new(16, 1);
        let present: Present = Arc::new(Mutex::new(HashSet::new()));
        with_probe(&st, &present);
        put_grid(&st, tkey(4, 10));
        st.sweep_unreachable();
        present.lock().unwrap().insert(tkey(4, 10));
        present.lock().unwrap().remove(&tkey(4, 10));
        st.sweep_unreachable();
        assert!(resident(&st, &tkey(4, 10)));
        assert_eq!(st.stats().released_grid, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_probe_no_release() {
        let st = SwaWindowStager::new(16, 1);
        put_grid(&st, tkey(1, 10));
        put_tip(&st, tkey(2, 20), 25);
        st.sweep_unreachable();
        assert!(resident(&st, &tkey(1, 10)) && resident(&st, &tkey(2, 20)));
        let s = st.stats();
        assert_eq!((s.released_grid, s.released_tip), (0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn grid_promotion_of_tip_keeps_grid_budget() {
        let st = SwaWindowStager::new(1, 1);
        put_tip(&st, tkey(1, 10), 15);
        put_grid(&st, tkey(2, 10));
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (s, t) = owned_slices(&bufs);
        assert!(st.enqueue(tkey(1, 10), s, t, true).is_none());
        let stats = st.stats();
        assert_eq!(stats.resident_grid, 1);
        assert_eq!(stats.resident_tip, 0);
        assert!(resident(&st, &tkey(1, 10)) && !is_tip(&st, &tkey(1, 10)));
        assert!(!resident(&st, &tkey(2, 10)) && st.was_evicted(&tkey(2, 10)));
        assert_eq!(stats.evicted_grid, 1);
        for tag in 3..=6u32 {
            put_tip(&st, tkey(tag, 10), 15);
            let bufs = vec![vec![1u8, 2, 3, 4]];
            let (s, t) = owned_slices(&bufs);
            assert!(st.enqueue(tkey(tag, 10), s, t, true).is_none());
            let stats = st.stats();
            assert!(stats.resident_grid <= 1);
            assert_eq!(stats.resident_tip, 0);
            assert!(resident(&st, &tkey(tag, 10)));
        }
        assert_eq!(st.stats().evicted_grid, 5);
    }

    // ===== prompt-offset hint keys =====

    fn put_hint(stager: &SwaWindowStager, key: Vec<TokenId>) {
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        let id = stager.enqueue_hint(key, slices, total, true).expect("hint enqueue");
        stager.wait_complete(id);
    }

    fn is_hint_flag(stager: &SwaWindowStager, key: &[TokenId]) -> bool {
        stager.cache.lock().unwrap().hints.contains(key)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_key_off_grid_is_admitted() {
        let st = SwaWindowStager::new(4, 2048);
        let key = tkey(1, 9856);
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue(key.clone(), slices, total, true).is_none(), "grid enqueue rejects off-grid");
        put_hint(&st, key.clone());
        assert!(resident(&st, &key) && st.is_hint(&key));
        let s = st.stats();
        assert_eq!((s.captured_hint, s.resident_hint, s.resident_grid, s.resident_tip), (1, 1, 0, 0));
        assert_eq!(st.tip_candidates(&tkey(1, 14000)), vec![(9856usize, 9856usize)]);
        assert!(st.tip_candidates(&tkey(2, 14000)).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn grid_and_tip_inserts_never_evict_hint() {
        let st = SwaWindowStager::new(2, 1);
        put_hint(&st, tkey(1, 100));
        for tag in 10..13u32 {
            put_grid(&st, tkey(tag, 20));
        }
        for tag in 20..23u32 {
            put_tip(&st, tkey(tag, 30), 35);
        }
        assert!(resident(&st, &tkey(1, 100)) && st.is_hint(&tkey(1, 100)));
        assert_eq!(st.stats().evicted_hint, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_budget_is_lru() {
        let st = SwaWindowStager::new(8, 1); // hint sub-limit 2
        put_hint(&st, tkey(1, 10));
        put_hint(&st, tkey(2, 10));
        put_hint(&st, tkey(3, 10));
        assert!(!resident(&st, &tkey(1, 10)) && !is_hint_flag(&st, &tkey(1, 10)));
        assert!(st.was_evicted(&tkey(1, 10)));
        assert!(resident(&st, &tkey(2, 10)) && resident(&st, &tkey(3, 10)));
        let s = st.stats();
        assert_eq!((s.evicted_hint, s.resident_hint, s.captured_hint), (1, 2, 3));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pool_total_bounded_by_cap() {
        for cap in [16usize, 4, 2] {
            let (g, t) = swa_snapshot_budgets(cap, None, true);
            let st = SwaWindowStager::with_tip_cap(g, t, 1);
            let h = swa_hint_cap(g);
            let mut grid_keys: Vec<Vec<TokenId>> = Vec::new();
            for i in 0..48u32 {
                match i % 4 {
                    0 => {
                        let k = tkey(1000 + i, 10);
                        put_grid(&st, k.clone());
                        grid_keys.push(k);
                    }
                    1 => put_hint(&st, tkey(2000 + i, 10)),
                    2 => put_tip(&st, tkey(3000 + i, 20), 25),
                    _ => {
                        // Re-hint a (possibly resident) grid key.
                        if let Some(k) = grid_keys.last() {
                            // `bufs` outlives `wait_complete`: the worker reads these pointers.
                            let bufs = vec![vec![1u8, 2, 3, 4]];
                            let (slices, total) = owned_slices(&bufs);
                            if let Some(id) = st.enqueue_hint(k.clone(), slices, total, true) {
                                st.wait_complete(id);
                            }
                        }
                    }
                }
                let s = st.stats();
                assert!(
                    s.resident_grid + s.resident_hint <= g,
                    "cap {cap} step {i}: pool {s:?} > {g}"
                );
                assert!(s.resident_hint <= h, "cap {cap} step {i}: hints {s:?} > {h}");
                assert!(s.resident_tip <= t, "cap {cap} step {i}: tips {s:?} > {t}");
                assert!(
                    s.resident_grid + s.resident_hint + s.resident_tip <= cap,
                    "cap {cap} step {i}: total {s:?}"
                );
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn grid_insert_evicts_grid_before_hint() {
        assert_eq!(
            [16usize, 12, 2, 1].map(swa_hint_cap),
            [4usize, 3, 1, 1]
        );
        let st = SwaWindowStager::with_tip_cap(4, 1, 1);
        put_hint(&st, tkey(1, 10));
        for tag in 10..14u32 {
            put_grid(&st, tkey(tag, 20));
        }
        let s = st.stats();
        assert_eq!((s.resident_hint, s.resident_grid), (1, 3));
        assert!(st.is_hint(&tkey(1, 10)));
        assert_eq!((s.evicted_hint, s.evicted_grid), (0, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn h_plus_one_hints_evict_oldest_hint_only() {
        // The tip pool is always carved out (G = 12, H = 3 from cap 16).
        {
            let (g, t) = swa_snapshot_budgets(16, None, true);
            let h = swa_hint_cap(g);
            assert_eq!(h, 3);
            let st = SwaWindowStager::with_tip_cap(g, t, 1);
            let hint = |i: u32| tkey(100 + i, 10);
            for i in 0..=h as u32 {
                put_hint(&st, hint(i));
                put_grid(&st, tkey(200 + i, 20));
            }
            // The (H+1)-th hint evicted the oldest hint (LRU), no other hint.
            assert!(!resident(&st, &hint(0)) && st.was_evicted(&hint(0)));
            for i in 1..=h as u32 {
                assert!(st.is_hint(&hint(i)), "hint {i} resident");
            }
            // Grid inserts past the pool never evict a resident hint.
            for j in 0..(g as u32 + 3) {
                put_grid(&st, tkey(300 + j, 20));
            }
            let s = st.stats();
            assert_eq!((s.evicted_hint, s.resident_hint), (1, h), "{s:?}");
            assert!(s.resident_grid + s.resident_hint <= g);
            for i in (1..=h as u32).rev() {
                assert!(st.get_for_reuse(&hint(i)).is_some(), "hint {i} hits");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_flag_on_resident_grid_moves_budget() {
        let st = SwaWindowStager::new(4, 1);
        put_grid(&st, tkey(1, 10));
        assert_eq!(st.stats().resident_grid, 1);
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue_hint(tkey(1, 10), slices, total, true).is_none());
        let s = st.stats();
        assert_eq!((s.resident_grid, s.resident_hint), (0, 1));
        assert!(st.is_hint(&tkey(1, 10)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_released_when_path_vanishes() {
        let st = SwaWindowStager::new(16, 1);
        let present: Present = Arc::new(Mutex::new(HashSet::new()));
        with_probe(&st, &present);
        present.lock().unwrap().insert(tkey(1, 10));
        put_hint(&st, tkey(1, 10));
        st.sweep_unreachable();
        present.lock().unwrap().remove(&tkey(1, 10));
        st.sweep_unreachable();
        assert!(!resident(&st, &tkey(1, 10)) && !is_hint_flag(&st, &tkey(1, 10)));
        let s = st.stats();
        assert_eq!((s.released_hint, s.released_grid, s.released_tip), (1, 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn unsent_hint_job_clears_flag() {
        // (a) no sender: nothing is sent, the flag is cleared again.
        let st = SwaWindowStager::new(4, 1);
        *st.tx.lock().unwrap() = None;
        let bufs = vec![vec![1u8, 2, 3, 4]];
        let (slices, total) = owned_slices(&bufs);
        assert!(st.enqueue_hint(tkey(1, 10), slices, total, true).is_none());
        assert!(!is_hint_flag(&st, &tkey(1, 10)));
        // (b) a failed job (length mismatch) clears the flag of a non-resident key.
        let st = SwaWindowStager::new(4, 1);
        let (slices, _) = owned_slices(&bufs);
        let id = st.enqueue_hint(tkey(2, 10), slices, 999, true).expect("enqueued");
        st.wait_complete(id);
        assert!(!resident(&st, &tkey(2, 10)) && !is_hint_flag(&st, &tkey(2, 10)));
        // (c) fail_job directly.
        let mut c = SnapshotCache::default();
        c.hints.insert(tkey(3, 10));
        fail_job(&mut c, 1, &tkey(3, 10));
        assert!(c.hints.is_empty());
    }

    /// t24 (lark replay 08:33:49-08:34:28): four requests were admitted with the turn tip at
    /// 9792 (`radix_reuse_eligible src=tip`); a later tip insert (11008, an extension of 9792)
    /// evicted 9792 as the superseded tip before two of them restored it, so both cold-prefilled
    /// (`swa_window_restore_failed_cold_retry`). A reuse pin keeps it resident until restore.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn t24_reuse_pin_survives_tip_eviction_until_restore() {
        let st = SwaWindowStager::with_tip_cap(4, 2, 1);
        let shared = tkey(7, 98);
        put_tip(&st, shared.clone(), 99);
        // Admission: the reuse is decided on `shared` and pinned (two followers).
        let pin_a = st.pin_for_reuse(&shared).expect("resident at admission");
        let pin_b = st.pin_for_reuse(&shared).expect("second follower");
        // A follower's own tip extends `shared` (superseded rule), then another tip: the tip
        // budget (2) overflows twice.
        let mut ext = shared.clone();
        ext.extend(500..512u32);
        put_tip(&st, ext.clone(), 120);
        put_tip(&st, tkey(8, 60), 70);
        put_tip(&st, tkey(9, 61), 71);
        // Restore time: the pinned snapshot is still there.
        assert!(st.get_for_reuse(&shared).is_some(), "pinned tip must survive tip eviction");
        assert!(!st.was_evicted(&shared));
        let s = st.stats();
        assert_eq!(s.evicted_tip, 2, "unpinned tips were evicted instead");
        // The first restore drops its pin: still pinned by the other follower.
        drop(pin_a);
        put_tip(&st, tkey(10, 62), 72);
        assert!(resident(&st, &shared), "one live pin still protects it");
        // The last pin dropped: the key is evictable again as before.
        drop(pin_b);
        assert!(st.cache.lock().unwrap().pins.is_empty());
        put_tip(&st, tkey(11, 63), 73);
        put_tip(&st, tkey(12, 64), 74);
        assert!(!resident(&st, &shared), "unpinned superseded/oldest tip goes again");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn t24_reuse_pin_survives_grid_hint_eviction_and_release() {
        // Grid: cap 2, the pinned oldest grid key is skipped, the next oldest goes.
        let st = SwaWindowStager::new(2, 1);
        put_grid(&st, tkey(1, 10));
        let pin = st.pin_for_reuse(&tkey(1, 10)).expect("resident");
        put_grid(&st, tkey(2, 20));
        put_grid(&st, tkey(3, 30));
        assert!(resident(&st, &tkey(1, 10)), "pinned grid key survives");
        assert!(!resident(&st, &tkey(2, 20)) && resident(&st, &tkey(3, 30)));
        // Every other grid key pinned too: the new key is the victim, the pool stays <= cap.
        let pin3 = st.pin_for_reuse(&tkey(3, 30)).expect("resident");
        put_grid(&st, tkey(4, 40));
        assert!(resident(&st, &tkey(1, 10)) && resident(&st, &tkey(3, 30)));
        assert!(!resident(&st, &tkey(4, 40)), "new key dropped when every other key is pinned");
        let s = st.stats();
        assert!(s.resident_grid + s.resident_hint <= 2, "pool stays within cap under pins");
        drop((pin, pin3));

        // Hint: hint_cap 1 at cap 4; the pinned hint is not the victim of a second hint.
        let st = SwaWindowStager::new(4, 1);
        put_hint(&st, tkey(5, 50));
        let pin = st.pin_for_reuse(&tkey(5, 50)).expect("resident");
        put_hint(&st, tkey(6, 60));
        assert!(resident(&st, &tkey(5, 50)), "pinned hint survives");
        drop(pin);

        // Release: a pinned key whose radix path vanished is kept until the pin drops.
        let st = SwaWindowStager::new(16, 1);
        let present: Present = Arc::new(Mutex::new(HashSet::new()));
        with_probe(&st, &present);
        present.lock().unwrap().insert(tkey(2, 20));
        put_tip(&st, tkey(2, 20), 25);
        st.sweep_unreachable();
        let pin = st.pin_for_reuse(&tkey(2, 20)).expect("resident");
        present.lock().unwrap().remove(&tkey(2, 20));
        st.sweep_unreachable();
        assert!(resident(&st, &tkey(2, 20)), "pinned key is not released");
        drop(pin);
        st.sweep_unreachable();
        assert!(!resident(&st, &tkey(2, 20)), "released once unpinned");

        // Not resident: no pin.
        assert!(st.pin_for_reuse(&tkey(9, 9)).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn t24_pins_keep_pool_and_hint_limits() {
        // (a) hint_cap 1: pinned hint A, a second hint B is the victim itself.
        let st = SwaWindowStager::new(4, 1);
        put_hint(&st, tkey(5, 50));
        let pin = st.pin_for_reuse(&tkey(5, 50)).expect("resident");
        put_hint(&st, tkey(6, 60));
        assert!(resident(&st, &tkey(5, 50)), "pinned hint stays");
        assert!(!resident(&st, &tkey(6, 60)), "new hint dropped, hint_cap holds");
        assert_eq!(st.stats().resident_hint, 1);
        drop(pin);

        // (b) every grid key pinned: a 5th is dropped; unpinned, the LRU victim goes again.
        let st = SwaWindowStager::new(4, 1);
        let mut pins = Vec::new();
        for i in 1..=4u32 {
            put_grid(&st, tkey(i, 10 * i as usize));
            pins.push(st.pin_for_reuse(&tkey(i, 10 * i as usize)).expect("resident"));
        }
        put_grid(&st, tkey(5, 50));
        assert!(!resident(&st, &tkey(5, 50)), "5th key dropped while all 4 are pinned");
        assert_eq!(st.stats().resident_grid, 4);
        drop(pins);
        put_grid(&st, tkey(6, 60));
        let s = st.stats();
        assert_eq!(s.resident_grid, 4, "pool back to cap after the pins drop");
        assert!(resident(&st, &tkey(6, 60)) && !resident(&st, &tkey(1, 10)), "LRU victim as before");
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use std::sync::mpsc::sync_channel;
    use std::time::Duration;

    // Poison a mutex by panicking on another thread while holding its guard.
    fn wp28h2_poison<T: Send + 'static>(m: Arc<Mutex<T>>) {
        let r = std::thread::spawn(move || {
            let _g = m.lock().unwrap();
            panic!("wp28h2: poison");
        })
        .join();
        assert!(r.is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_worker_loop_uses_owned_bytes() {
        // A discrete-GPU style job: `owned` bytes are published as-is, no slice is read.
        let (tx, rx) = sync_channel::<Job>(1);
        let done: Arc<(Mutex<HashSet<u64>>, Condvar)> = Arc::new((Mutex::new(HashSet::new()), Condvar::new()));
        let cache = Arc::new(Mutex::new(SnapshotCache::default()));
        let (d2, c2) = (Arc::clone(&done), Arc::clone(&cache));
        let h = std::thread::spawn(move || worker_loop(rx, d2, c2, 4));
        assert!(tx.send(Job { id: 7, key: vec![1, 2], slices: Vec::new(), total: 3, owned: Some(vec![9, 8, 7]) }).is_ok(), "send failed: receiver dropped");
        drop(tx);
        assert!(h.join().is_ok(), "joined thread panicked");
        assert!(done.0.lock().unwrap().contains(&7));
        let c = cache.lock().unwrap();
        assert_eq!(*c.map.get(&vec![1u32, 2]).expect("published").0, vec![9u8, 8, 7]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_enqueue_without_sender_returns_none() {
        let stager = SwaWindowStager::new(2, 1);
        *stager.tx.lock().unwrap() = None;
        let bufs = [vec![1u8, 2]];
        assert!(stager.enqueue(vec![1], vec![(bufs[0].as_ptr(), 2)], 2, true).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_enqueue_with_poisoned_sender_lock_returns_none() {
        let stager = SwaWindowStager::new(2, 1);
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                let _g = stager.tx.lock().unwrap();
                panic!("wp28h2: poison tx");
            })
            .join()
        });
        assert!(r.is_err());
        let bufs = [vec![1u8, 2]];
        assert!(stager.enqueue(vec![1], vec![(bufs[0].as_ptr(), 2)], 2, true).is_none());
        // Drop could not release the sender, so it would join forever: leak the stager (one idle thread).
        std::mem::forget(stager);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_poisoned_cache_lock_skips_publish_but_marks_done() {
        let stager = SwaWindowStager::new(2, 1);
        wp28h2_poison(Arc::clone(&stager.cache));
        assert!(stager.get_for_reuse(&[1]).is_none());
        let bufs = [vec![4u8, 5]];
        let id = stager.enqueue(vec![1], vec![(bufs[0].as_ptr(), 2)], 2, true).expect("enqueue");
        stager.wait_complete(id);
        assert!(stager.get_for_reuse(&[1]).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_poisoned_done_and_worker_locks_are_tolerated_by_drop() {
        let stager = SwaWindowStager::new(2, 1);
        let d = Arc::clone(&stager.done);
        let r = std::thread::spawn(move || {
            let _g = d.0.lock().unwrap();
            panic!("wp28h2: poison done");
        })
        .join();
        assert!(r.is_err());
        let bufs = [vec![4u8, 5]];
        // The worker cannot mark done (poisoned lock) but still publishes and keeps running.
        let id = stager.enqueue(vec![3], vec![(bufs[0].as_ptr(), 2)], 2, true).expect("enqueue");
        let t0 = std::time::Instant::now();
        while stager.get_for_reuse(&[3]).is_none() {
            assert!(t0.elapsed() < Duration::from_secs(5), "worker must publish id {id}");
            std::thread::sleep(Duration::from_millis(5));
        }
        // Poisoned worker-handle lock: Drop skips the join (the worker exits once the sender drops).
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                let _g = stager.worker.lock().unwrap();
                panic!("wp28h2: poison worker");
            })
            .join()
        });
        assert!(r.is_err());
        drop(stager);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_enqueue_backpressure_returns_none() {
        let stager = SwaWindowStager::new(64, 1);
        let bufs = [vec![1u8, 2]];
        let mut accepted = Vec::new();
        let mut rejected = 0usize;
        {
            // Holding the done lock blocks the worker after its first job, so the 1-slot channel fills.
            let _hold = stager.done.0.lock().unwrap();
            for k in 0..8u32 {
                match stager.enqueue(vec![k], vec![(bufs[0].as_ptr(), 2)], 2, true) {
                    Some(id) => accepted.push(id),
                    None => rejected += 1,
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        assert!(rejected >= 6, "rejected {rejected}");
        assert!(!accepted.is_empty() && accepted.len() <= 2, "accepted {accepted:?}");
        for id in accepted {
            stager.wait_complete(id);
        }
    }
}
