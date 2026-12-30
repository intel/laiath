// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Cache session verbs — Wave C commit C3 (see
//! `docs/architecture/session-aware-cache-lifecycle.md`).
//!
//! This module is the deliberate seam between `cache_session`'s D9-clean,
//! `laiath-cache`-free registry and `laiath-cache::radix::RadixTree`'s
//! control-plane primitives (`acquire_session_ref`/`release_session_ref`,
//! `pin_with_ttl`/`unpin`, `demote_path_kv_to_disk`). Unlike `cache_session.rs`,
//! this file IS allowed to reference `laiath_cache` types — that is the whole
//! point of the seam. It still must never learn cache-internal resource
//! identity (`BlockId`/`GdnSlotId`/`DiskId`); see the `d9_layering_gate` test
//! below, which scans only this file's *non-test* code for those names.
//!
//! ## Verb inventory
//!
//! - [`drain_pending_cleanup`] — the drain step `cache_session`'s
//!   mark-then-drain lifecycle was built for.
//! - [`pin_session`] / [`set_session_priority`] / [`demote_session`] /
//!   [`release_session`] — the four of the five design-doc verbs whose
//!   implementation lives here (the fifth, `open_cache_session`, is just
//!   `cache_session::open_session` and needs no cache-side translation).
//! - [`attach_path`] — C4's entry point. It now has production callers via
//!   `attach_finalized_prefix` in `state.rs`, wired from the three terminal
//!   radix inserts (`run_mtp_speculative_qwen`, `run_mtp_speculative_gemma4`,
//!   AR `finalize`).
//!
//! `#![allow(dead_code)]`: most of this module still has no non-test caller —
//! `attach_path` is the exception (see above); the remaining verbs
//! (`pin_session`/`set_session_priority`/`demote_session`/`release_session`)
//! await a later commit (C5's API surface). Mirrors the per-item
//! `#[allow(dead_code)]` precedent set by `cache_session.rs`'s own
//! not-yet-wired registry ops (`open_session`/`close_session`/etc.), applied
//! at module scope here because that describes most of what's below.
#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use abi_stable::std_types::RString;
use laiath_cache::radix::{
    DemoteOutcome, PinMode, PinOutcome, PrefixMeta, RadixTree, ReleaseRefOutcome,
};
use laiath_engine_abi::{EngineError, RCacheControl, RCacheControlOutcome, RCacheControlVariant};

use crate::cache_session::{self, CacheSessionHandle, CloseOutcome, RecordOutcome};

// ---------------------------------------------------------------------
// Pin budget, one-shot latch
// ---------------------------------------------------------------------

/// Default pin budget percent (was the `PIN_BUDGET_PERCENT` const, 10);
/// overridable via `LAIATH_PIN_BUDGET_PCT` (integer 1-90).
const PIN_BUDGET_PERCENT_DEFAULT: usize = 30;

static PIN_BUDGET_SET: AtomicBool = AtomicBool::new(false);

/// Fast-hierarchy pin budget base: KV pool + GDN pool + host blob store
/// (saturating sum). The SSD tier is never part of it.
pub fn pin_budget_base_bytes(kv_pool_bytes: u64, gdn_pool_bytes: u64, host_store_bytes: u64) -> u64 {
    kv_pool_bytes
        .saturating_add(gdn_pool_bytes)
        .saturating_add(host_store_bytes)
}

/// Reads `LAIATH_PIN_BUDGET_PCT`: unset -> default silently; out of range
/// (not 1..=90) or unparsable -> default plus one warn event.
fn pin_budget_percent_from_env() -> usize {
    match std::env::var("LAIATH_PIN_BUDGET_PCT") {
        Err(_) => PIN_BUDGET_PERCENT_DEFAULT,
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(p) if (1..=90).contains(&p) => p,
            _ => {
                tracing::warn!(
                    event = "pin_budget_pct_invalid",
                    value = %v,
                    default = PIN_BUDGET_PERCENT_DEFAULT,
                    "LAIATH_PIN_BUDGET_PCT invalid (want integer 1-90); using default"
                );
                PIN_BUDGET_PERCENT_DEFAULT
            }
        },
    }
}

/// One-shot: configures `rt`'s pin budget as the env percent (default 30) of
/// `total_pool_bytes` (the `pin_budget_base_bytes` base). If `total_pool_bytes == 0`, sets NOTHING and does NOT
/// consume the latch (so the budget stays fail-closed today — every
/// `pin_with_ttl` rejects — and a later real call can still configure it).
/// Idempotent after the first successful (non-zero) call — a later call
/// with a different value is a no-op.
///
/// LOCK DISCIPLINE (D11): future callers (C5/C6) must clone the `RadixTree`
/// `Arc` and read pool footprints WHILE holding `EngineState.coord`, then
/// drop that guard BEFORE calling this function, e.g.:
///
/// ```ignore
/// let (rt, total_pool_bytes) = {
///     let guard = engine_state.coord.lock().unwrap();
///     let pool = guard.pool();
///     (guard.radix_tree().cloned(), pool.total_blocks() * pool.block_size_bytes)
/// }; // guard dropped here
/// cache_session_verbs::ensure_pin_budget(&rt, total_pool_bytes);
/// ```
///
/// This function's own signature (a plain `usize` and a `&RadixTree`) makes
/// it structurally impossible to call while still holding `coord` — there is
/// no way to pass `coord` in — but the caller-side discipline of dropping the
/// guard first still needs to be spelled out here for whoever wires the real
/// caller.
pub fn ensure_pin_budget(rt: &RadixTree, total_pool_bytes: usize) {
    if total_pool_bytes == 0 {
        return;
    }
    if PIN_BUDGET_SET
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        let budget = total_pool_bytes.saturating_mul(pin_budget_percent_from_env()) / 100;
        rt.set_pin_budget_bytes(budget);
    }
}

static DEVICE_PIN_BUDGET_SET: AtomicBool = AtomicBool::new(false);

/// docs/architecture/adr-pin-device-only.md §4: one-shot, configures `rt`'s
/// SEPARATE `PinMode::DeviceOnly` budget from `LAIATH_DEVICE_PIN_BUDGET_BYTES`
/// (default unset -> `0` -> fail-closed: every device-only pin request is
/// refused with `OverBudget` until an operator opts in). Unlike
/// `ensure_pin_budget`, this is an ABSOLUTE byte count the operator sets
/// directly (`--device-pin-budget-bytes` CLI flag / the env var, explicit env
/// wins per the codebase's usual CLI-to-env convention), not a percentage of
/// pool size — a device-only pin walls off VRAM from `alloc_n_with_evict`'s
/// reclaimable pool for its entire TTL, so auto-deriving it the way the
/// combined `pin_budget_bytes` is would risk starving ordinary allocation
/// under a default nobody chose. Idempotent after the first call, mirroring
/// `ensure_pin_budget`'s one-shot latch — but unlike that function, this one
/// does not need `total_pool_bytes` to be non-zero first (there's no
/// percentage to compute), so it always consumes the latch on first call.
pub fn ensure_device_pin_budget(rt: &RadixTree) {
    if DEVICE_PIN_BUDGET_SET
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        let budget = std::env::var("LAIATH_DEVICE_PIN_BUDGET_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        rt.set_device_pin_budget_bytes(budget);
    }
}

/// Test-only reset of the process-global one-shot device-pin-budget latch —
/// sibling of `reset_pin_budget_latch_for_test` below.
#[cfg(test)]
pub(crate) fn reset_device_pin_budget_latch_for_test() {
    DEVICE_PIN_BUDGET_SET.store(false, Ordering::Relaxed);
}

// ---------------------------------------------------------------------
// Drain
// ---------------------------------------------------------------------

/// Tally of one [`drain_pending_cleanup`] pass.
///
/// PROCESS-GLOBAL, NOT PER-HANDLE: a drain pass processes every entry
/// `pending_cleanup` returns, which is every marked session in the
/// process registry (including ones a caller's own `release_session` had
/// nothing to do with, e.g. ones a concurrent sweep just marked). A
/// caller cannot read this report as "what happened to my paths" -- e.g.
/// `ReleaseReport::drain.demoted` can be nonzero even when every one of
/// the releasing session's own paths came back `shared_retained`. If a
/// future caller needs a per-handle answer ("did closing MY session
/// actually free anything"), this struct needs per-handle breakdown added
/// -- not attempted here, since nothing in Wave C yet needs it.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct DrainReport {
    pub entries: usize,
    pub paths: usize,
    pub finalized: usize,
    pub demoted: usize,
    pub demote_refused: usize,
    /// Demote deferred onto the background worker queue instead of being
    /// performed inline (R2: SGLang-aligned split — refcount release/unpin
    /// stay inline, only the actual NVMe write is backgrounded). Also counts
    /// a demote queued for the engine driver thread (issue 507: an off-thread
    /// caller on a discrete GPU never issues the GPU copy itself).
    pub demote_queued: usize,
    /// `release_session_ref` returned `Released` — another session still
    /// holds a live ref on this shared prefix node. Unreferenced only;
    /// its pin/tier state belongs to the survivor and is left untouched.
    pub shared_retained: usize,
    /// `release_session_ref` returned `NoRefHeld` — the entry exists but
    /// `session_ref` was already 0 (reachable via the documented
    /// insert-overwrite re-finalize drift). Nothing to release; state is
    /// conservatively left alone.
    pub no_ref_held: usize,
    /// `release_session_ref` returned `NotFound` — no exact-match entry at
    /// this path. Nothing to release.
    pub not_found: usize,
}

// ---------------------------------------------------------------------
// R2: background KV-demote worker (SGLang-aligned split — refcount
// release/unpin stay inline on the driver thread; only the actual NVMe
// write is backgrounded).
// ---------------------------------------------------------------------

/// Queue cap for the background KV-demote worker. Overflow falls back to an
/// inline (blocking) demote — never drops work. Placeholder, same
/// TODO-tune-via-A/B family as MAX_CACHE_SESSIONS / PIN_BUDGET_PERCENT.
const DEMOTE_QUEUE_CAP: usize = 1024;

static DEMOTE_WORKER_STARTED: AtomicBool = AtomicBool::new(false);
static DEMOTE_WORKER_READY: AtomicBool = AtomicBool::new(false);

/// Process-global cumulative counters for demotes/refusals actually
/// performed by the background worker (`run_demote_queue_once`).
///
/// G-NEW-N(c): `DrainReport`'s `demote_refused` counter is filled in only
/// for the SAME-CALL inline-fallback path (`try_queue_demote` returned
/// `false`) — by the time a QUEUED demote is actually attempted, on the
/// worker thread, the `DrainReport` that queued it (`demote_queued += 1`)
/// has already been returned to its caller, so there is structurally no
/// report left to update. These counters are the async counterpart: a
/// caller/observability tool can combine a `DrainReport`'s own
/// `demote_refused` with `background_demote_refused_total()` to see the
/// full refusal picture instead of only the synchronous half.
static DEMOTE_WORKER_DEMOTED_TOTAL: AtomicUsize = AtomicUsize::new(0);
static DEMOTE_WORKER_REFUSED_TOTAL: AtomicUsize = AtomicUsize::new(0);

/// Cumulative count of demotes the background worker has actually
/// performed (`DemoteOutcome::Demoted`) across this process's lifetime.
/// See `DEMOTE_WORKER_DEMOTED_TOTAL`'s doc for why this can't live on a
/// per-call `DrainReport` instead.
pub fn background_demote_demoted_total() -> usize {
    DEMOTE_WORKER_DEMOTED_TOTAL.load(Ordering::Relaxed)
}

/// Cumulative count of demotes the background worker has refused
/// (`NoOffload`/`Pinned`/`Declined`) across this process's lifetime — the
/// async counterpart to `DrainReport::demote_refused`. See
/// `DEMOTE_WORKER_DEMOTED_TOTAL`'s doc.
pub fn background_demote_refused_total() -> usize {
    DEMOTE_WORKER_REFUSED_TOTAL.load(Ordering::Relaxed)
}

fn demote_queue() -> &'static (Mutex<VecDeque<Vec<u32>>>, Condvar) {
    static Q: OnceLock<(Mutex<VecDeque<Vec<u32>>>, Condvar)> = OnceLock::new();
    Q.get_or_init(|| (Mutex::new(VecDeque::new()), Condvar::new()))
}

/// Push `path` onto the background demote queue. Returns `false` (queue
/// not ready / at cap) when the caller must demote inline instead — this
/// function never silently drops work.
///
/// Between push and pop the tree can change: the path may be re-pinned by
/// a later `pin_session` (the deferred demote then returns `Pinned`,
/// counted as refused — correct, not a regression) or evicted and
/// re-inserted at the same path (the documented re-finalize drift; the
/// demote then targets a different entry, data-safe, same class as
/// `demote_session`'s SHARING CAVEAT). Both are benign, already-accepted
/// risk classes, not bugs introduced by queuing.
fn try_queue_demote(path: &[u32]) -> bool {
    if !DEMOTE_WORKER_READY.load(Ordering::Acquire) {
        return false;
    }
    let (lock, cvar) = demote_queue();
    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= DEMOTE_QUEUE_CAP {
        return false;
    }
    q.push_back(path.to_vec());
    drop(q);
    cvar.notify_one();
    true
}

/// Drain the current queue contents and demote each path. Runs on the
/// background worker thread in production; called directly (no thread) by
/// tests to drive the queued path deterministically. Never holds the
/// queue lock across `demote_path_kv_to_disk` (would violate this file's
/// own no-blocking-while-locked posture for drain_pending_cleanup).
pub(crate) fn run_demote_queue_once(rt: &RadixTree) -> (usize, usize) {
    let (lock, _cvar) = demote_queue();
    let batch: Vec<Vec<u32>> = {
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.drain(..).collect()
    };
    let mut demoted = 0usize;
    let mut refused = 0usize;
    let mut deferred = 0usize;
    for path in batch {
        // ADR `docs/architecture/adr-host-kv-tier.md` §3.3/§7.1 (G-1 fix):
        // try the host tier first; `demote_path_kv_to_host` falls through to
        // `demote_path_kv_to_disk` UNCHANGED when no host hook is installed
        // (or the host store declines), so this is byte-identical to the old
        // direct disk call on every config that hasn't wired the host hook.
        // This is not a window-only-spill context, so `swa_window_only=false`.
        match rt.demote_path_kv_to_host(&path, false) {
            DemoteOutcome::Demoted => demoted += 1,
            // Issue 507: on a discrete GPU this worker is not the device-op
            // thread, so the demote (a GPU copy) is handed on to the engine
            // driver thread; neither demoted nor refused here.
            DemoteOutcome::Deferred => deferred += 1,
            _ => refused += 1,
        }
    }
    if deferred > 0 {
        tracing::debug!(event = "cache_session_demote_queue_deferred_to_driver", deferred);
    }
    if demoted > 0 || refused > 0 {
        DEMOTE_WORKER_DEMOTED_TOTAL.fetch_add(demoted, Ordering::Relaxed);
        DEMOTE_WORKER_REFUSED_TOTAL.fetch_add(refused, Ordering::Relaxed);
        tracing::debug!(event = "cache_session_demote_queue_drained", demoted, refused);
        if refused > 0 {
            // G-NEW-N(c): same event name + counter field
            // (`cache_session_drain_ref_leak_signal` / `demote_refused`)
            // `drain_pending_cleanup`'s tail warn uses for its own,
            // same-call refusals, so a log-scraping observability tool
            // watching for that one event name reconciles BOTH the
            // synchronous and the async (this) refusal source instead of
            // only ever seeing the synchronous half. `source` disambiguates
            // which path produced a given log line; `entries`/`no_ref_held`
            // are always 0 here (this is a worker-thread drain of already-
            // queued paths, not a fresh `pending_cleanup` pass).
            tracing::warn!(
                event = "cache_session_drain_ref_leak_signal",
                source = "background_worker",
                no_ref_held = 0,
                demote_refused = refused,
                entries = 0,
            );
        }
    }
    (demoted, refused)
}

/// One-shot: start the background demote worker thread for this process.
/// Idempotent (safe to call every finalize). Call ONLY from a production
/// call site that owns an `Arc<RadixTree>` (state.rs, inside the sycl
/// driver) — never from a test, never from this file. C5's verb-API
/// surface must call this too (alongside `ensure_pin_budget`) so
/// API-triggered drains also get the async demote path.
///
/// SINGLE-TREE ASSUMPTION: the worker binds to the FIRST `rt` it is ever
/// called with, while the queue itself is process-global and carries only
/// token paths. A second `RadixTree` in the same process (two engines) would
/// have its queued demotes applied against the first tree instead. Bounded
/// (a demote is pin/lock-vetoed and tier-only, so the worst case is a
/// spurious demote there plus a missed one here — never wrong KV data), but
/// this is why the queue item is a bare path today: `drain_pending_cleanup`
/// only holds `&RadixTree`, not an `Arc`. Widen both if a second tree ever
/// becomes real.
pub fn ensure_demote_worker(rt: &Arc<RadixTree>) {
    if DEMOTE_WORKER_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let rt_bg = Arc::clone(rt);
    let spawn_result = std::thread::Builder::new()
        .name("laiath-cache-session-demote".into())
        .spawn(move || {
            let (lock, cvar) = demote_queue();
            loop {
                let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                while q.is_empty() {
                    q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                drop(q);
                // A panic inside `demote_path_kv_to_disk` would otherwise
                // kill this thread while `DEMOTE_WORKER_READY` stays true —
                // every later drain would then queue work no one consumes,
                // breaking `try_queue_demote`'s "never silently drops work"
                // contract until the queue hits its cap. Catch it, un-latch
                // so a later `ensure_demote_worker` can respawn, and exit.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _active = crate::exit_quiesce::enter();
                    run_demote_queue_once(&rt_bg);
                }));
                if r.is_err() {
                    // READY first: stop new pushes before releasing the
                    // one-shot latch, so no window queues onto a dead worker.
                    DEMOTE_WORKER_READY.store(false, Ordering::Release);
                    DEMOTE_WORKER_STARTED.store(false, Ordering::Release);
                    tracing::error!(
                        event = "cache_session_demote_worker_panicked",
                        "background demote worker panicked; reverting to inline demote"
                    );
                    return;
                }
            }
        });
    match spawn_result {
        Ok(_) => DEMOTE_WORKER_READY.store(true, Ordering::Release),
        Err(e) => {
            // Spawn failed: do NOT leave the latch consumed — a later
            // call (or a later finalize) must be able to retry.
            DEMOTE_WORKER_STARTED.store(false, Ordering::Release);
            tracing::warn!(
                event = "cache_session_demote_worker_spawn_failed",
                error = %e,
                "could not spawn background demote worker; falling back to inline demote"
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn clear_demote_queue_for_test() {
    let (lock, _cvar) = demote_queue();
    lock.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

#[cfg(test)]
pub(crate) fn set_demote_worker_ready_for_test(ready: bool) {
    DEMOTE_WORKER_READY.store(ready, Ordering::Release);
}

/// Test-only reset of the cumulative background-demote counters (G-NEW-N(c)),
/// mirroring `clear_demote_queue_for_test`'s isolation role for the queue
/// itself, so exact-value assertions against these process-global counters
/// don't depend on test execution order in the shared test binary.
#[cfg(test)]
pub(crate) fn reset_background_demote_totals_for_test() {
    DEMOTE_WORKER_DEMOTED_TOTAL.store(0, Ordering::Relaxed);
    DEMOTE_WORKER_REFUSED_TOTAL.store(0, Ordering::Relaxed);
}

/// Observability hook for the ordering fix in `state.rs`'s
/// `attach_finalized_prefix`: whether the one-shot demote-worker latch has
/// ever been consumed in this process.
#[cfg(test)]
pub(crate) fn demote_worker_started_for_test() -> bool {
    DEMOTE_WORKER_STARTED.load(Ordering::Acquire)
}

/// Test-only latch override. Forcing this to `true` makes `ensure_demote_worker`
/// a no-op (the one-shot has already been "consumed") without actually
/// spawning a thread -- used by `cache_control_dispatch` tests so exercising
/// a verb's happy path doesn't spawn a REAL background worker that would
/// otherwise race with `demote_is_queued_when_the_worker_is_ready`'s own
/// manual queue draining (that test assumes nothing else is consuming the
/// shared process-global demote queue).
#[cfg(test)]
pub(crate) fn set_demote_worker_started_for_test(started: bool) {
    DEMOTE_WORKER_STARTED.store(started, Ordering::Release);
}

/// The drain step `cache_session`'s mark-then-drain lifecycle was built for.
///
/// INVARIANT: NEVER holds the registry lock across a `laiath-cache` call —
/// `cache_session::pending_cleanup` already returns owned data, so this falls
/// out naturally, but it is stated here as an explicit invariant anyway:
/// `demote_path_kv_to_host` (the real call below — it falls through to
/// `demote_path_kv_to_disk` UNCHANGED when no host hook is installed or the
/// host store declines) blocks on NVMe I/O on its disk fallback leg, and
/// holding any lock across it would be a correctness bug, not just a perf
/// one.
///
/// Per path: `release_session_ref` first; `unpin` + `demote_path_kv_to_host`
/// fire ONLY when the release outcome is `ReleaseRefOutcome::ReleasedLast` —
/// any other outcome means another session may still be relying on this
/// path's pin/tier state (or the state can no longer be attributed), so
/// nothing further is touched for that path. The ordering WITHIN the
/// `ReleasedLast` branch is still load-bearing for the DISK FALLBACK leg:
/// `unpin` MUST precede `demote`, or a fallback to `demote_path_kv_to_disk`
/// will see the node still pinned and return `DemoteOutcome::Pinned` instead
/// of actually demoting it. This ordering requirement does NOT apply to the
/// host arm itself — per ADR `docs/architecture/adr-host-kv-tier.md` §5.3(c),
/// T1 (host-demote) is deliberately NOT pin-vetoed, so a pinned node succeeds
/// there regardless of unpin ordering; the requirement only survives because
/// the disk fallback is still pin-vetoed. R2 moved
/// only the `demote` half off-thread when the background worker is ready
/// (`demote_queued` instead of `demoted`/`demote_refused`); `unpin` stays
/// inline and unconditional, so the ordering above is preserved either way
/// (the queued demote observes an already-unpinned node).
///
/// Each path is processed AT MOST once per logical drain: `pending_cleanup`
/// TAKES `token_paths` (see `cache_session.rs`), so a concurrent second call
/// to this function (or any other `pending_cleanup` caller) sees an empty
/// vec for an entry already claimed by an in-flight drain — this is what
/// prevents double-releasing a non-idempotent `session_ref` decrement.
pub fn drain_pending_cleanup(rt: &RadixTree, now: Instant) -> DrainReport {
    let mut report = DrainReport::default();
    for entry in cache_session::pending_cleanup(now) {
        report.entries += 1;
        for path in entry.token_paths {
            report.paths += 1;
            match rt.release_session_ref(&path) {
                ReleaseRefOutcome::ReleasedLast => {
                    // Exclusively owned by the session being drained
                    // (best-effort; see `ReleaseRefOutcome`'s own doc for
                    // the documented drift caveat this does not fully
                    // close). unpin MUST precede demote for the DISK
                    // fallback leg, or demote_path_kv_to_disk sees the node
                    // still pinned and returns DemoteOutcome::Pinned instead
                    // of actually demoting; the host arm (tried first, below)
                    // is deliberately NOT pin-vetoed (ADR §5.3(c)), so this
                    // ordering requirement no longer applies to it.
                    rt.unpin(&path);
                    if try_queue_demote(&path) {
                        report.demote_queued += 1;
                    } else {
                        // G-1 fix: host tier first, same fallback contract as
                        // `run_demote_queue_once` above (see its comment).
                        match rt.demote_path_kv_to_host(&path, false) {
                            DemoteOutcome::Demoted => report.demoted += 1,
                            // Issue 507: queued for the engine driver thread
                            // (off-thread caller on a discrete GPU).
                            DemoteOutcome::Deferred => report.demote_queued += 1,
                            DemoteOutcome::NoOffload
                            | DemoteOutcome::Pinned
                            | DemoteOutcome::Declined => {
                                report.demote_refused += 1;
                            }
                        }
                    }
                }
                // Another session still holds a live ref on this shared
                // prefix node. Unreference ONLY — never force-free (design
                // doc's release_session contract: "shared prefix nodes are
                // only unreferenced, never force-freed"). Its pin, budget
                // charge, and tier belong to the survivor and must be left
                // exactly as-is.
                ReleaseRefOutcome::Released => report.shared_retained += 1,
                // Entry was replaced under us (re-finalize drift) or was
                // never referenced. Conservatively touch nothing — other
                // sessions may still believe they hold this path. Any
                // lingering PinRecord is bounded by its own mandatory TTL
                // (expire_pins).
                ReleaseRefOutcome::NoRefHeld => report.no_ref_held += 1,
                ReleaseRefOutcome::NotFound => report.not_found += 1,
            }
        }
        if cache_session::finalize_cleanup(entry.handle) {
            report.finalized += 1;
        }
    }
    if report.no_ref_held > 0 || report.demote_refused > 0 {
        tracing::warn!(
            event = "cache_session_drain_ref_leak_signal",
            no_ref_held = report.no_ref_held,
            demote_refused = report.demote_refused,
            entries = report.entries,
        );
    } else if report.entries > 0 {
        tracing::debug!(
            event = "cache_session_drain",
            entries = report.entries,
            demoted = report.demoted,
            demote_queued = report.demote_queued,
        );
    }
    report
}

// ---------------------------------------------------------------------
// Verb 2: pin_session
// ---------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum PinSessionOutcome {
    Pinned {
        pinned: usize,
        refreshed: usize,
        skipped: usize,
    },
    /// Budget exceeded partway through. Every pin THIS CALL newly created
    /// (`PinOutcome::Pinned`) is rolled back via `unpin`; pins that were
    /// merely `Refreshed` (pre-existing) are left as-is — we didn't create
    /// that state, so we don't destroy it.
    OverBudget {
        requested: usize,
        pinned: usize,
        budget: usize,
    },
    /// No `ttl` argument given AND the session has no stored `pin_ttl`
    /// either.
    MissingTtl,
    NotFound,
}

/// Sequence: `drain_pending_cleanup` -> `ensure_pin_budget` +
/// `ensure_device_pin_budget` -> `session_snapshot(handle, now)` -> resolve
/// `effective_ttl` -> pin every path in the snapshot, rolling back this
/// call's own newly-created pins on the first `OverBudget`.
///
/// `mode` (docs/architecture/adr-pin-device-only.md §6) selects
/// `PinMode::FastHierarchy` (today's only historical behavior) or
/// `PinMode::DeviceOnly` (hard pin) UNIFORMLY for every path the session
/// holds — a session cannot mix modes across its own paths in one call.
pub fn pin_session(
    rt: &RadixTree,
    total_pool_bytes: usize,
    handle: CacheSessionHandle,
    ttl: Option<Duration>,
    mode: PinMode,
    now: Instant,
) -> PinSessionOutcome {
    drain_pending_cleanup(rt, now);
    ensure_pin_budget(rt, total_pool_bytes);
    ensure_device_pin_budget(rt);

    let snapshot = match cache_session::session_snapshot(handle, now) {
        Some(s) => s,
        None => return PinSessionOutcome::NotFound,
    };
    let effective_ttl = match ttl.or(snapshot.pin_ttl) {
        Some(t) => t,
        None => return PinSessionOutcome::MissingTtl,
    };

    let mut pinned = 0usize;
    let mut refreshed = 0usize;
    let mut skipped = 0usize;
    let mut newly_pinned: Vec<Vec<u32>> = Vec::new();

    for path in &snapshot.token_paths {
        match rt.pin_with_ttl_mode(path, effective_ttl, mode) {
            PinOutcome::Pinned => {
                pinned += 1;
                newly_pinned.push(path.clone());
            }
            PinOutcome::Refreshed => refreshed += 1,
            PinOutcome::NotFound | PinOutcome::NotResident => skipped += 1,
            PinOutcome::OverBudget {
                requested,
                pinned: p,
                budget,
            } => {
                for rolled_back in &newly_pinned {
                    rt.unpin(rolled_back);
                }
                tracing::info!(
                    event = "cache_session_pin",
                    paths = snapshot.token_paths.len(),
                    path_tokens = snapshot.token_paths.iter().map(|p| p.len()).sum::<usize>(),
                    pinned,
                    refreshed,
                    skipped,
                    outcome = "over_budget",
                    pinned_bytes = rt.pinned_bytes(),
                    budget = rt.pin_budget(),
                );
                return PinSessionOutcome::OverBudget {
                    requested,
                    pinned: p,
                    budget,
                };
            }
        }
    }

    tracing::info!(
        event = "cache_session_pin",
        paths = snapshot.token_paths.len(),
        path_tokens = snapshot.token_paths.iter().map(|p| p.len()).sum::<usize>(),
        pinned,
        refreshed,
        skipped,
        outcome = "pinned",
        pinned_bytes = rt.pinned_bytes(),
        budget = rt.pin_budget(),
    );
    PinSessionOutcome::Pinned {
        pinned,
        refreshed,
        skipped,
    }
}

// ---------------------------------------------------------------------
// Verb 3: set_session_priority
// ---------------------------------------------------------------------

/// Returns the number of paths that actually resolved to a live radix
/// entry and had their priority re-asserted (NOT the session's total
/// `token_paths` count -- a stale path that was evicted/never inserted
/// contributes 0, matching `raise_path_priority`'s own per-path signal
/// rather than silently over-reporting), or `None` for an
/// unknown/draining handle.
///
/// Sequence: `drain_pending_cleanup` -> `raise_session_priority` -> for each
/// path, `raise_path_priority` directly. Refcount-untouched by construction
/// (not by cancellation of an acquire+release pair), so this cannot perturb
/// another concurrent drain's `ReleasedLast` determination, and does not
/// risk ending by lowering priority when the entry's `session_ref` happens
/// to be 0 (the bug the old acquire+release trick had).
///
/// RANGE CLAMP (load-bearing, do not "simplify" away): the registry-side
/// `cache_session::raise_session_priority` stores an UNCLAMPED `u32`
/// high-water mark — it is D9-gated against naming any `laiath_cache` type,
/// so it structurally cannot know what `PrefixMeta::PRIO_HIGH` is, and its
/// own tests exercise values like 7 and 9. `raise_path_priority`, by
/// contrast, `debug_assert!`s `priority <= PrefixMeta::PRIO_HIGH` and warns
/// that an out-of-range value "permanently parks this entry in the immune
/// class" (nothing can ever lower a ref-free raise). Handing the raw
/// effective priority straight through therefore panics any debug build for
/// `priority > PRIO_HIGH`, and in release silently parks the entry as
/// permanently eviction-immune. This seam is the only layer that can see
/// both sides, so the clamp lives here. Saturating (rather than rejecting)
/// matches `PrefixMeta`'s own documented "PRIO_* is a numeric rank, never
/// appended above PRIO_HIGH's current value" invariant: every value above
/// the ceiling already means exactly `PRIO_HIGH`.
pub fn set_session_priority(
    rt: &RadixTree,
    handle: CacheSessionHandle,
    priority: u32,
    now: Instant,
) -> Option<usize> {
    drain_pending_cleanup(rt, now);
    let (effective_priority, paths) = cache_session::raise_session_priority(handle, priority, now)?;
    let cache_priority = effective_priority.min(PrefixMeta::PRIO_HIGH);
    // Count only paths that actually resolved to a live radix entry --
    // `raise_path_priority` returns `false` for a stale path (evicted,
    // never inserted, etc.), and reporting `paths.len()` unconditionally
    // would silently count no-ops as "re-asserted".
    let reasserted = paths
        .iter()
        .filter(|path| rt.raise_path_priority(path, cache_priority))
        .count();
    Some(reasserted)
}

// ---------------------------------------------------------------------
// Verb 4: demote_session
// ---------------------------------------------------------------------

#[derive(Default, Debug, PartialEq, Eq)]
pub struct DemoteReport {
    pub demoted: usize,
    /// F-6: no longer counts pinned paths once a host hook is installed —
    /// T1 (host-demote) succeeds on pinned entries by design (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §5.3(c)); only
    /// `DemoteOutcome::Pinned`, which now fires only on the DISK-only
    /// fallback (no host hook installed, or the host store declined), is
    /// tallied here.
    pub pinned_refused: usize,
    pub declined: usize,
    pub no_offload: usize,
    /// Issue 507: paths whose demote was queued for the engine driver thread
    /// (the verb ran off that thread on a discrete GPU). Not yet demoted.
    pub deferred: usize,
}

/// Sequence: `drain_pending_cleanup` -> `session_snapshot` (CLONE — the
/// session stays open and attributed, refs are NOT released by this verb) ->
/// `demote_path_kv_to_host` per path (falls through to
/// `demote_path_kv_to_disk` UNCHANGED when no host hook is installed or the
/// host store declines), tallied into the report.
///
/// SHARING CAVEAT (deliberately not fixed here): unlike `drain_pending_cleanup`,
/// this verb consults NO refcount before demoting -- it acts on every path
/// in the session's own `token_paths` regardless of whether another live
/// session's `session_ref` also covers that exact path. `demote_path_kv_to_host`
/// is expected to be data-safe even so (blocks are refcounted independently),
/// but a session sharing a path with another can still see it demoted (to
/// host, or to disk on fallback) by a THIRD party's explicit `demote_session`
/// call -- a latency regression, not a correctness one. Note the pin veto
/// itself is now tier-dependent: the host arm does NOT refuse a pinned node
/// (ADR §5.3(c)); only the disk fallback still does, so `pinned_refused`
/// above no longer fires once a host hook is installed.
/// This is an explicit user command (unlike the implicit drain F1 was about),
/// so it is left as-is pending a deliberate design call on whether
/// `demote_session` should gate on sole ownership (`session_ref == 1`).
pub fn demote_session(
    rt: &RadixTree,
    handle: CacheSessionHandle,
    now: Instant,
) -> Option<DemoteReport> {
    drain_pending_cleanup(rt, now);
    let snapshot = cache_session::session_snapshot(handle, now)?;
    let mut report = DemoteReport::default();
    for path in &snapshot.token_paths {
        // G-1 fix: host tier first (see `run_demote_queue_once`'s comment
        // for the fallback contract this relies on).
        match rt.demote_path_kv_to_host(path, false) {
            DemoteOutcome::Demoted => report.demoted += 1,
            DemoteOutcome::Pinned => report.pinned_refused += 1,
            DemoteOutcome::Declined => report.declined += 1,
            DemoteOutcome::NoOffload => report.no_offload += 1,
            DemoteOutcome::Deferred => report.deferred += 1,
        }
    }
    Some(report)
}

// ---------------------------------------------------------------------
// Verb 5: release_session
// ---------------------------------------------------------------------

pub struct ReleaseReport {
    pub closed: CloseOutcome,
    pub drain: DrainReport,
}

/// Sequence: `close_session` [marks if pathful, via the EXISTING mark-then-
/// drain machinery] THEN `drain_pending_cleanup`.
///
/// Does NOT iterate `token_paths` directly — the whole point of routing
/// through `close_session`+`drain` is that C1's mark-then-drain already
/// handles "empty the paths exactly once, safely"; this must not duplicate
/// that logic.
pub fn release_session(rt: &RadixTree, handle: CacheSessionHandle, now: Instant) -> ReleaseReport {
    let closed = cache_session::close_session(handle, now);
    let drain = drain_pending_cleanup(rt, now);
    ReleaseReport { closed, drain }
}

// ---------------------------------------------------------------------
// C4's entry point. Callers: `attach_finalized_prefix` in `state.rs`, from
// the three terminal radix inserts (`run_mtp_speculative_qwen`,
// `run_mtp_speculative_gemma4`, AR `finalize`). None of them holds
// `EngineState.coord` at the call — required, see `attach_finalized_prefix`.
// ---------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum AttachOutcome {
    Attached,
    AlreadyAttached,
    NoEntry,
    NotFound,
}

/// Sequence: `drain_pending_cleanup` -> read the session's `priority` via
/// `session_snapshot` -> `acquire_session_ref` on `path` -> `record_path`.
/// A `record_path` outcome other than `Inserted` rolls the just-acquired ref
/// back out (net-zero) rather than leaking it.
///
/// The `.min(PrefixMeta::PRIO_HIGH)` clamp is the same one
/// [`set_session_priority`] applies, and for the same reason — see its doc
/// for the full rationale. It is needed on BOTH paths: the registry keeps an
/// unclamped high-water `u32`, so once any caller has raised a session above
/// `PRIO_HIGH`, every LATER `attach_path` on that session would otherwise
/// replay the out-of-range value onto each newly attached path via
/// `acquire_session_ref`'s `fetch_max`. `acquire_session_ref` has no
/// `debug_assert` of its own, so that leak would be silent in debug builds
/// too — strictly worse than the `set_session_priority` case, which at
/// least panics loudly.
pub fn attach_path(
    rt: &RadixTree,
    handle: CacheSessionHandle,
    path: &[u32],
    now: Instant,
) -> AttachOutcome {
    drain_pending_cleanup(rt, now);
    let priority = match cache_session::session_snapshot(handle, now) {
        Some(s) => s.priority.min(PrefixMeta::PRIO_HIGH),
        None => return AttachOutcome::NotFound,
    };
    if !rt.acquire_session_ref(path, priority) {
        return AttachOutcome::NoEntry;
    }
    match cache_session::record_path(handle, path, now) {
        RecordOutcome::Inserted => AttachOutcome::Attached,
        RecordOutcome::Duplicate => {
            rollback_acquire(rt, path, priority);
            AttachOutcome::AlreadyAttached
        }
        RecordOutcome::NotFound => {
            rollback_acquire(rt, path, priority);
            AttachOutcome::NotFound
        }
    }
}

/// Undo the `acquire_session_ref` call `attach_path` makes before it knows
/// whether `record_path` will succeed. This is NOT simply "discard the
/// release outcome": if the ref this call just took was the path's only
/// ref (`ReleaseRefOutcome::ReleasedLast`), `release_session_ref` resets
/// priority to `PRIO_NORMAL` UNCONDITIONALLY — including wiping out a
/// priority some other, unrelated caller raised via `raise_path_priority`
/// (a ref-free, non-owning raise with no ref of its own to protect it).
/// That is the same failure shape `set_session_priority`'s old
/// acquire+release trick had (fixed by switching that verb to
/// `raise_path_priority`); `attach_path` still needs the acquire (it is
/// genuinely taking a reference, not just raising a hint), so instead of
/// removing the pairing we restore what a `ReleasedLast` rollback would
/// otherwise destroy: re-assert `priority` (the value this call itself
/// tried to acquire with) via the ref-free setter. This does not perfectly
/// reconstruct whatever the entry's priority was before this call — only
/// the crate's own `PRIO_*` domain (currently NORMAL/HIGH) — but it means
/// a rolled-back attach can never regress a shared path's priority below
/// what this call was itself willing to contribute.
fn rollback_acquire(rt: &RadixTree, path: &[u32], priority: u32) {
    if rt.release_session_ref(path) == ReleaseRefOutcome::ReleasedLast {
        rt.raise_path_priority(path, priority);
    }
}

/// Test-only reset of the process-global one-shot pin-budget latch, so
/// `ensure_pin_budget` tests can isolate themselves from each other in the
/// shared test binary.
#[cfg(test)]
pub(crate) fn reset_pin_budget_latch_for_test() {
    PIN_BUDGET_SET.store(false, Ordering::Relaxed);
}

// ---------------------------------------------------------------------
// placement_hints: plan_id -> radix reference verbs
// ---------------------------------------------------------------------

/// Applies the `plan_hints` registry's decisions to the radix tree: tier refs
/// per bound path, re-tier (acquire new before releasing old), p0 release,
/// the p3 -> p2 degrade and idle expiry.
///
/// LOCK DISCIPLINE: the registry functions return owned data, so no registry
/// lock is held across a radix call; callers must not hold the coord lock
/// (`release_path_refs` can fire the block release hook).
pub(crate) mod plan_hints_verbs {
    use super::*;
    use crate::plan_hints::{self, AdmitOutcome, BoundPath, HintRequest, HINT_TIER_NONE};
    use laiath_cache::radix::{PathHold, PathRefOutcome, ReleasePathReport};

    static HINT_P3_DEGRADED_TOTAL: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// Process-wide count of p3 hints degraded to p2.
    pub fn hint_p3_degraded_total() -> u64 {
        HINT_P3_DEGRADED_TOTAL.load(Ordering::Relaxed)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum HintApplied {
        Ok,
        UnknownPlan,
        Degraded,
        /// p0 release (or nothing bindable): the request must not bind its
        /// finalized path. Reported as `ok`.
        NoBind,
        CapFull,
        /// Amend for a plan that is not registered yet: stored as the plan's
        /// pending hint, applied when its request is admitted.
        Pending,
    }

    impl HintApplied {
        pub(crate) fn as_str(self) -> &'static str {
            match self {
                HintApplied::Ok | HintApplied::NoBind => "ok",
                HintApplied::UnknownPlan => "unknown_plan",
                HintApplied::Degraded => "degraded",
                HintApplied::CapFull => "cap_full",
                HintApplied::Pending => "pending",
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct HintReport {
        pub(crate) applied: HintApplied,
        pub(crate) tier_requested: u8,
        /// `HINT_TIER_NONE` when nothing was applied.
        pub(crate) tier_applied: u8,
    }

    /// Serialises every plan-hint mutation (admit, bind, expiry drain). Outermost
    /// plan-hint lock: never take it under the registry, tree or pins lock, nor
    /// with the engine `coord` lock held. Under it, `release_path_refs` ->
    /// `remove_leaf` fires the block release hook, which takes `coord`
    /// (laiath-engine-base), so the order is `APPLY` -> `coord`.
    static APPLY: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// `reason`: `over_budget` (requested/pinned/budget set) or `not_resident`
    /// (a path node could not be pinned; those three are 0).
    fn degraded(plan_id: &str, reason: &'static str, requested: usize, pinned: usize, budget: usize) {
        HINT_P3_DEGRADED_TOTAL.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            event = "placement_hint_p3_degraded",
            plan_id = %plan_id,
            reason,
            requested,
            pinned,
            budget,
            "p3 hint could not be pinned; applied p2 to the whole path"
        );
    }

    fn sum_release(a: ReleasePathReport, b: ReleasePathReport) -> ReleasePathReport {
        ReleasePathReport {
            nodes: a.nodes + b.nodes,
            freed: a.freed + b.freed,
            gdn_stripped: a.gdn_stripped + b.gdn_stripped,
            gdn_strip_deferred: a.gdn_strip_deferred + b.gdn_strip_deferred,
            shared_kept: a.shared_kept + b.shared_kept,
        }
    }

    /// One `release_path_refs` line per plan release (p0 or expiry): the
    /// summed `ReleasePathReport` over the plan's paths (`freed >= 1` shows
    /// the p0 release freed the leader's nodes).
    fn log_release(
        rt: &RadixTree,
        plan_id: &str,
        cause: &'static str,
        tier: u8,
        paths: usize,
        r: ReleasePathReport,
    ) {
        tracing::info!(
            event = "release_path_refs",
            plan_id = %plan_id,
            cause,
            tier,
            paths,
            nodes = r.nodes,
            freed = r.freed,
            gdn_stripped = r.gdn_stripped,
            gdn_strip_deferred = r.gdn_strip_deferred,
            shared_kept = r.shared_kept,
            pinned_bytes = rt.pinned_bytes(),
            budget = rt.pin_budget(),
            "plan released its path refs"
        );
    }

    /// Moves every path in `paths` to `new_tier`: acquire the new tier's refs
    /// on all of them, THEN release `old` with each path's OLD hold (a
    /// shared node never has zero tier refs in between). A p3 `OverBudget`
    /// rolls back this call's p3 refs on the paths already done and applies p2
    /// to every path instead (never partial). A path whose end is gone
    /// (`NotFound`) is dropped from the registry. The surviving paths are
    /// stored with their NEW holds. Returns the tier actually applied; when it
    /// differs from `new_tier` the stored tier is updated.
    fn apply_tier(
        rt: &RadixTree,
        plan_id: &str,
        paths: &[BoundPath],
        old: Option<u8>,
        new_tier: u8,
    ) -> u8 {
        let mut applied = new_tier;
        let mut new_holds: Vec<Option<PathHold>> = vec![None; paths.len()];
        if new_tier == 3 {
            let mut done: Vec<usize> = Vec::new();
            for (i, bp) in paths.iter().enumerate() {
                let (outcome, hold) = rt.acquire_path_refs_held(&bp.tokens, 3);
                match outcome {
                    PathRefOutcome::OverBudget { .. } | PathRefOutcome::NotPinnable => {
                        for j in done.drain(..) {
                            if let Some(h) = new_holds[j].take() {
                                rt.release_path_refs_held(&paths[j].tokens, 3, &h);
                            }
                        }
                        match outcome {
                            PathRefOutcome::OverBudget {
                                requested,
                                pinned,
                                budget,
                            } => degraded(plan_id, "over_budget", requested, pinned, budget),
                            _ => degraded(plan_id, "not_resident", 0, 0, 0),
                        }
                        applied = 2;
                        break;
                    }
                    PathRefOutcome::Applied { .. } => {
                        new_holds[i] = Some(hold);
                        done.push(i);
                    }
                    PathRefOutcome::NotFound => {}
                }
            }
        }
        if applied != 3 {
            for (i, bp) in paths.iter().enumerate() {
                let (outcome, hold) = rt.acquire_path_refs_held(&bp.tokens, applied);
                new_holds[i] = matches!(outcome, PathRefOutcome::Applied { .. }).then_some(hold);
            }
        }
        if let Some(old) = old {
            for bp in paths {
                rt.release_path_refs_held(&bp.tokens, old, &bp.hold);
            }
        }
        let kept: Vec<BoundPath> = paths
            .iter()
            .zip(new_holds)
            .filter_map(|(bp, h)| h.map(|hold| BoundPath { tokens: bp.tokens.clone(), hold }))
            .collect();
        plan_hints::set_paths(plan_id, kept);
        if applied != new_tier {
            plan_hints::set_tier(plan_id, applied);
        }
        tracing::info!(
            event = "placement_hint_retier",
            plan_id = %plan_id,
            old = old.unwrap_or(255),
            new_tier,
            applied,
            paths = paths.len(),
            path_tokens = paths.iter().map(|bp| bp.tokens.len()).sum::<usize>(),
            pinned_bytes = rt.pinned_bytes(),
            budget = rt.pin_budget(),
        );
        applied
    }

    /// Admission of a hint request (`plan_id` + tier). Configures the pin
    /// budget first. See `plan_hints::admit` for the registry outcomes.
    pub(crate) fn admit(
        rt: &RadixTree,
        base_bytes: usize,
        req: &HintRequest,
        now: Instant,
    ) -> HintReport {
        let _apply = APPLY.lock().unwrap_or_else(|e| e.into_inner());
        ensure_pin_budget(rt, base_bytes);
        drain_expired_locked(rt, now);
        admit_locked(rt, req, now)
    }

    /// Admission for `handle_open`: under `APPLY`, takes the plan's latest
    /// pending hint (the request's own declare, or an amend that arrived before
    /// the plan was registered) and admits that instead of `req`'s own tier and
    /// scope. Returns the report and the hint actually admitted.
    pub(crate) fn admit_with_pending(
        rt: &RadixTree,
        base_bytes: usize,
        req: &HintRequest,
        now: Instant,
    ) -> (HintReport, HintRequest) {
        let _apply = APPLY.lock().unwrap_or_else(|e| e.into_inner());
        ensure_pin_budget(rt, base_bytes);
        drain_expired_locked(rt, now);
        let mut eff = req.clone();
        if let Some((tier, scope)) = plan_hints::pending_take(&req.plan_id) {
            eff.tier = tier;
            eff.scope = scope;
        }
        let report = admit_locked(rt, &eff, now);
        (report, eff)
    }

    /// Amend: a registered plan is re-tiered through `admit`; a plan that is
    /// not in the registry yet (request still queued, expired by the drain, or
    /// released by a concurrent p0) creates no entry (D25) and the hint is
    /// stored as the plan's pending hint, which `admit_with_pending` applies.
    /// The lookup runs under `APPLY`, after the expiry drain.
    pub(crate) fn admit_existing(
        rt: &RadixTree,
        base_bytes: usize,
        req: &HintRequest,
        now: Instant,
    ) -> HintReport {
        let _apply = APPLY.lock().unwrap_or_else(|e| e.into_inner());
        ensure_pin_budget(rt, base_bytes);
        drain_expired_locked(rt, now);
        if plan_hints::lookup(&req.plan_id).is_none() {
            plan_hints::pending_write(req);
            return HintReport {
                applied: HintApplied::Pending,
                tier_requested: req.tier,
                tier_applied: HINT_TIER_NONE,
            };
        }
        plan_hints::pending_update_if_present(req);
        admit_locked(rt, req, now)
    }

    /// `admit` body after the drain; the caller holds `APPLY`.
    fn admit_locked(rt: &RadixTree, req: &HintRequest, now: Instant) -> HintReport {
        let report = |applied, tier_applied| HintReport {
            applied,
            tier_requested: req.tier,
            tier_applied,
        };
        match plan_hints::admit(req, now) {
            AdmitOutcome::New | AdmitOutcome::Same => report(HintApplied::Ok, req.tier),
            AdmitOutcome::Retier { old_tier, paths } => {
                let applied = apply_tier(rt, &req.plan_id, &paths, Some(old_tier), req.tier);
                if applied == req.tier {
                    report(HintApplied::Ok, applied)
                } else {
                    report(HintApplied::Degraded, applied)
                }
            }
            AdmitOutcome::Release { old_tier, paths } => {
                if let Some(old) = old_tier {
                    let r = paths.iter().fold(ReleasePathReport::default(), |acc, bp| {
                        sum_release(acc, rt.release_path_refs_held(&bp.tokens, old, &bp.hold))
                    });
                    log_release(rt, &req.plan_id, "p0", old, paths.len(), r);
                }
                report(HintApplied::NoBind, 0)
            }
            AdmitOutcome::CapFull => {
                tracing::warn!(
                    event = "placement_hint_cap_full",
                    plan_id = %req.plan_id,
                    "plan registry full; request served unbound"
                );
                report(HintApplied::CapFull, HINT_TIER_NONE)
            }
        }
    }

    /// Binds a finalized token path to `plan_id`: `session_ref` +1 and the
    /// plan's tier refs on every path node. A duplicate path is skipped.
    /// A p3 over the budget degrades the whole plan to p2 (bound paths
    /// included).
    ///
    /// Order: acquire first, record after, and roll back a lost duplicate
    /// race. Recording before the acquire would leave a recorded path with
    /// no refs when the radix has no entry for it, and a later release would
    /// then steal another holder's refs.
    pub(crate) fn bind_path(
        rt: &RadixTree,
        base_bytes: usize,
        plan_id: &str,
        path: &[u32],
        now: Instant,
    ) -> HintReport {
        let _apply = APPLY.lock().unwrap_or_else(|e| e.into_inner());
        ensure_pin_budget(rt, base_bytes);
        let Some((tier, bound)) = plan_hints::lookup(plan_id) else {
            return HintReport {
                applied: HintApplied::UnknownPlan,
                tier_requested: HINT_TIER_NONE,
                tier_applied: HINT_TIER_NONE,
            };
        };
        let mut report = HintReport {
            applied: HintApplied::Ok,
            tier_requested: tier,
            tier_applied: tier,
        };
        // A record with the same tokens is a duplicate only while its hold is
        // still current (entry not evicted / re-inserted); a stale one is
        // re-acquired below and its old hold released.
        let mut stale: Option<BoundPath> = None;
        let mut bound = bound;
        if let Some(i) = bound.iter().position(|b| b.tokens.as_slice() == path) {
            if rt.hold_is_current(path, &bound[i].hold) {
                return report;
            }
            stale = Some(bound.remove(i));
        }
        let mut applied = tier;
        let (mut outcome, mut hold) = rt.acquire_path_refs_held(path, tier);
        let degrade = match outcome {
            PathRefOutcome::OverBudget {
                requested,
                pinned,
                budget,
            } => Some(("over_budget", requested, pinned, budget)),
            PathRefOutcome::NotPinnable => Some(("not_resident", 0, 0, 0)),
            _ => None,
        };
        if let Some((reason, requested, pinned, budget)) = degrade {
            degraded(plan_id, reason, requested, pinned, budget);
            applied = 2;
            (outcome, hold) = rt.acquire_path_refs_held(path, 2);
            // Already-bound paths follow, so the stored tier stays uniform.
            // (A stale record of this path is excluded: it is released below
            // and re-recorded with the new hold.)
            apply_tier(rt, plan_id, &bound, Some(3), 2);
            plan_hints::set_tier(plan_id, 2);
            report.applied = HintApplied::Degraded;
            report.tier_applied = 2;
        }
        if let Some(old) = &stale {
            // Release the stale hold at the tier it was taken with (the plan's
            // tier before any degrade).
            rt.release_path_refs_held(path, tier, &old.hold);
        }
        if !matches!(outcome, PathRefOutcome::Applied { .. }) {
            if stale.is_some() {
                // The path end is gone: drop the stale record.
                plan_hints::set_paths(
                    plan_id,
                    plan_hints::lookup(plan_id).map(|l| l.1).unwrap_or_default().into_iter()
                        .filter(|b| b.tokens.as_slice() != path)
                        .collect(),
                );
            }
            report.applied = HintApplied::NoBind;
            report.tier_applied = HINT_TIER_NONE;
            return report;
        }
        let recorded = if stale.is_some() {
            plan_hints::replace_path(plan_id, path, hold.clone(), now)
                || plan_hints::record_path(plan_id, path, hold.clone(), now)
        } else {
            plan_hints::record_path(plan_id, path, hold.clone(), now)
        };
        if !recorded {
            // Duplicate (lost race) or the plan vanished: undo this call.
            rt.release_path_refs_held(path, applied, &hold);
        }
        report
    }

    /// Releases the paths of every idle p1/p2 plan once and removes it; the
    /// caller holds `APPLY`.
    fn drain_expired_locked(rt: &RadixTree, now: Instant) -> usize {
        let mut n = 0;
        for (id, tier, paths) in plan_hints::pending_expired(now) {
            let r = paths.iter().fold(ReleasePathReport::default(), |acc, bp| {
                sum_release(acc, rt.release_path_refs_held(&bp.tokens, tier, &bp.hold))
            });
            log_release(rt, &id, "expired", tier, paths.len(), r);
            plan_hints::finalize_expired(&id);
            n += 1;
        }
        n
    }
}

// ---------------------------------------------------------------------
// `engine_cache_control` dispatch (Wave C / C5, ABI v0.22) — see
// `docs/architecture/session-aware-cache-lifecycle.md` D14.
// ---------------------------------------------------------------------
//
// Deliberately NOT `#[cfg(feature = "sycl")]`-gated (unlike its caller,
// `engine_cache_control` in `lib.rs`): the whole point of this seam is that
// it takes an `Option<&Arc<RadixTree>>` and a plain `usize` rather than
// reaching into `EngineState` itself, so it is exercisable by ordinary
// `#[cfg(test)]` unit tests in the default, non-sycl build.

/// Builds an `RCacheControlOutcome` from a resolved handle (`0` when the
/// verb did not resolve to a real session) and a verb-specific JSON report.
fn jv<T: Into<serde_json::Value>>(v: T) -> serde_json::Value {
    v.into()
}

/// Build a JSON object without `serde_json::json!` (whose expansion unwraps a
/// `to_value` Result at every value).
fn json_obj<const N: usize>(pairs: [(&str, serde_json::Value); N]) -> serde_json::Value {
    serde_json::Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn cache_control_outcome(handle: u64, payload: serde_json::Value) -> RCacheControlOutcome {
    RCacheControlOutcome {
        schema_version: crate::CACHE_CONTROL_SCHEMA_VERSION,
        _pad: [0; 4],
        handle,
        payload_json: RString::from(payload.to_string()),
        _reserved: [0; 4],
    }
}

fn close_outcome_str(c: CloseOutcome) -> &'static str {
    match c {
        CloseOutcome::Removed => "removed",
        CloseOutcome::MarkedPendingCleanup => "marked_pending_cleanup",
        CloseOutcome::NotFound => "not_found",
    }
}

fn drain_report_json(d: &DrainReport) -> serde_json::Value {
    // `background_demote_*_total` are process-cumulative, NOT this-call's numbers
    // (unlike the fields above them, which describe only this one drain). They are
    // exposed here because this JSON payload is the only externally-reachable
    // surface for these counters (G-NEW-N(c) audit finding, 2026-09-16): the
    // `pub fn`s live in a crate-private module.
    json_obj([("entries", jv(d.entries)), ("paths", jv(d.paths)), ("finalized", jv(d.finalized)), ("demoted", jv(d.demoted)), ("demote_refused", jv(d.demote_refused)), ("demote_queued", jv(d.demote_queued)), ("shared_retained", jv(d.shared_retained)), ("no_ref_held", jv(d.no_ref_held)), ("not_found", jv(d.not_found)), ("background_demote_demoted_total", jv(background_demote_demoted_total())), ("background_demote_refused_total", jv(background_demote_refused_total()))])
}

/// Dispatches one `engine_cache_control` verb against an optional live
/// `RadixTree`. Mirrors `state.rs`'s `as_enum()` error-handling precedent
/// (an `Err(_)` — an unknown discriminant from a newer api.exe — falls
/// through to a graceful default, never a panic).
///
/// `rt = None` (Flat backend / radix-off) still supports `OpenCacheSession`
/// (the session registry is radix-independent) and `ReleaseSession` (still
/// frees registry bookkeeping via `cache_session::close_session` directly);
/// `SetSessionPriority` / `PinSession` / `DemoteSession` require a live tree
/// and report `no_radix` without calling into the `cache_session_verbs`
/// verb functions above (which all take `&RadixTree`, not an `Option`).
pub fn cache_control_dispatch(
    rt: Option<&Arc<RadixTree>>,
    total_pool_bytes: usize,
    req: &RCacheControl,
    now: Instant,
) -> Result<RCacheControlOutcome, EngineError> {
    let variant = match req.as_enum() {
        Ok(v) => v,
        Err(_) => {
            // Unknown verb from a newer api.exe than this engine build
            // recognizes — a graceful in-band refusal, never a panic or
            // EngineError.
            return Ok(cache_control_outcome(
                0,
                json_obj([("verb", jv("unknown")), ("outcome", jv("unknown_verb"))]),
            ));
        }
    };

    match variant {
        RCacheControlVariant::OpenCacheSession {
            priority,
            pin_ttl_ms,
        } => {
            // Best-effort: drain before opening if a tree is live, same as
            // every other verb's leading drain pass. Result intentionally
            // ignored/logged only via `drain_pending_cleanup`'s own tracing
            // -- opening a session must not fail because an unrelated
            // drain observation was noteworthy.
            if let Some(rt) = rt {
                let _ = drain_pending_cleanup(rt, now);
            }
            let pin_ttl = pin_ttl_ms.into_option().map(Duration::from_millis);
            match cache_session::open_session(*priority, pin_ttl, now) {
                Some(handle) => {
                    // A brand-new session holds no paths yet, but starting
                    // the worker here means it is already running by the
                    // time a later attach/release needs it.
                    if let Some(rt) = rt {
                        ensure_demote_worker(rt);
                    }
                    Ok(cache_control_outcome(
                        handle.0,
                        json_obj([("verb", jv("open_cache_session")), ("outcome", jv("opened"))]),
                    ))
                }
                None => Ok(cache_control_outcome(
                    0,
                    json_obj([("verb", jv("open_cache_session")), ("outcome", jv("registry_saturated"))]),
                )),
            }
        }

        RCacheControlVariant::SetSessionPriority { handle, priority } => {
            let Some(rt) = rt else {
                return Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("set_session_priority")), ("outcome", jv("no_radix"))]),
                ));
            };
            let h = CacheSessionHandle(*handle);
            // Exhaustive match (no `_` arm): a live session was found iff
            // `Some(_)`; `None` (unknown/draining handle) must never spawn
            // the worker.
            match set_session_priority(rt, h, *priority, now) {
                Some(reasserted) => {
                    ensure_demote_worker(rt);
                    Ok(cache_control_outcome(
                        *handle,
                        json_obj([("verb", jv("set_session_priority")), ("outcome", jv("ok")), ("reasserted", jv(reasserted))]),
                    ))
                }
                None => Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("set_session_priority")), ("outcome", jv("not_found"))]),
                )),
            }
        }

        RCacheControlVariant::PinSession {
            handle,
            ttl_ms,
            device_only,
        } => {
            let Some(rt) = rt else {
                return Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("pin_session")), ("outcome", jv("no_radix"))]),
                ));
            };
            let ttl = ttl_ms.into_option().map(Duration::from_millis);
            let mode = if *device_only {
                PinMode::DeviceOnly
            } else {
                PinMode::FastHierarchy
            };
            let outcome = pin_session(
                rt,
                total_pool_bytes,
                CacheSessionHandle(*handle),
                ttl,
                mode,
                now,
            );
            // Exhaustive match on `PinSessionOutcome`: only `Pinned` /
            // `OverBudget` / `MissingTtl` prove the handle resolved to a
            // real, live session; `NotFound` must never spawn the worker.
            let worker_needed = match &outcome {
                PinSessionOutcome::Pinned { .. }
                | PinSessionOutcome::OverBudget { .. }
                | PinSessionOutcome::MissingTtl => true,
                PinSessionOutcome::NotFound => false,
            };
            if worker_needed {
                ensure_demote_worker(rt);
            }
            let payload = match outcome {
                PinSessionOutcome::Pinned {
                    pinned,
                    refreshed,
                    skipped,
                } => json_obj([("verb", jv("pin_session")), ("outcome", jv("pinned")), ("pinned", jv(pinned)), ("refreshed", jv(refreshed)), ("skipped", jv(skipped)), ("device_only", jv(*device_only))]),
                PinSessionOutcome::OverBudget {
                    requested,
                    pinned,
                    budget,
                } => json_obj([("verb", jv("pin_session")), ("outcome", jv("over_budget")), ("requested", jv(requested)), ("pinned", jv(pinned)), ("budget", jv(budget)), ("device_only", jv(*device_only))]),
                PinSessionOutcome::MissingTtl => {
                    json_obj([("verb", jv("pin_session")), ("outcome", jv("missing_ttl"))])
                }
                PinSessionOutcome::NotFound => {
                    json_obj([("verb", jv("pin_session")), ("outcome", jv("not_found"))])
                }
            };
            Ok(cache_control_outcome(*handle, payload))
        }

        RCacheControlVariant::DemoteSession { handle } => {
            let Some(rt) = rt else {
                return Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("demote_session")), ("outcome", jv("no_radix"))]),
                ));
            };
            let outcome = demote_session(rt, CacheSessionHandle(*handle), now);
            // Exhaustive match: `Some(_)` proves a live session; `None`
            // (unknown/draining handle) must never spawn the worker.
            match outcome {
                Some(report) => {
                    ensure_demote_worker(rt);
                    Ok(cache_control_outcome(
                        *handle,
                        json_obj([("verb", jv("demote_session")), ("outcome", jv("ok")), ("demoted", jv(report.demoted)), ("pinned_refused", jv(report.pinned_refused)), ("declined", jv(report.declined)), ("no_offload", jv(report.no_offload)), ("deferred", jv(report.deferred))]),
                    ))
                }
                None => Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("demote_session")), ("outcome", jv("not_found"))]),
                )),
            }
        }

        RCacheControlVariant::ReleaseSession { handle } => match rt {
            Some(rt) => {
                let report = release_session(rt, CacheSessionHandle(*handle), now);
                // Exhaustive match: only `Removed` / `MarkedPendingCleanup`
                // prove the handle resolved to a real session that was
                // actually closed here; `NotFound` must never spawn the
                // worker.
                let worker_needed = match report.closed {
                    CloseOutcome::Removed | CloseOutcome::MarkedPendingCleanup => true,
                    CloseOutcome::NotFound => false,
                };
                if worker_needed {
                    ensure_demote_worker(rt);
                }
                Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("release_session")), ("outcome", jv(close_outcome_str(report.closed))), ("drain", jv(drain_report_json(&report.drain)))]),
                ))
            }
            None => {
                // Radix off: still free registry bookkeeping directly via
                // `cache_session::close_session` -- there is no tree to
                // drain against, but the registry entry itself must not
                // leak just because the radix backend is disabled.
                let closed = cache_session::close_session(CacheSessionHandle(*handle), now);
                Ok(cache_control_outcome(
                    *handle,
                    json_obj([("verb", jv("release_session")), ("outcome", jv("closed_no_radix")), ("closed", jv(close_outcome_str(closed)))]),
                ))
            }
        },

        RCacheControlVariant::PlanHint {
            plan_id,
            tier,
            scope,
        } => {
            use crate::plan_hints::{self, HINT_TIER_NONE};
            let tier = (*tier).min(3);
            crate::tokenize_reuse::release_for_hint(plan_id.as_str(), tier, None);
            let pin_json = |applied: &str, tier_applied: u8, rt: Option<&Arc<RadixTree>>| {
                json_obj([("verb", jv("plan_hint")), ("applied", jv(applied)), ("tier_requested", jv(tier)), ("tier_applied", jv(tier_applied)), ("degraded_total", jv(plan_hints_verbs::hint_p3_degraded_total())), ("pin_budget_bytes", jv(rt.map(|r| r.pin_budget()).unwrap_or(0))), ("pinned_bytes", jv(rt.map(|r| r.pinned_bytes()).unwrap_or(0)))])
            };
            let Some(rt) = rt else {
                return Ok(cache_control_outcome(
                    0,
                    pin_json("no_radix", HINT_TIER_NONE, None),
                ));
            };
            let req = plan_hints::HintRequest {
                plan_id: plan_id.to_string(),
                tier,
                scope: *scope,
            };
            // D25: an unknown plan_id never creates a registry entry; the hint
            // is kept as the plan's pending hint (`HintApplied::Pending`).
            let r = plan_hints_verbs::admit_existing(rt, total_pool_bytes, &req, now);
            if r.applied == plan_hints_verbs::HintApplied::Pending {
                tracing::info!(
                    event = "placement_hint_pending",
                    plan_id = %plan_id,
                    tier,
                    "plan_hint for a plan not registered yet stored as pending"
                );
            }
            Ok(cache_control_outcome(
                0,
                pin_json(r.applied.as_str(), r.tier_applied, Some(rt)),
            ))
        }

        // `RCacheControlVariant` is `#[non_exhaustive]` at the type level
        // (crossing the `NonExhaustive` FFI wrapper), so `rustc` requires
        // this wildcard even though `as_enum()` today only ever returns one
        // of the five variants matched above. Same graceful fallback as the
        // `Err(_)` (unrecognized discriminant) branch above -- unreachable
        // in practice for a variant this crate itself defines, but never a
        // panic if it somehow were.
        _ => Ok(cache_control_outcome(
            0,
            json_obj([("verb", jv("unknown")), ("outcome", jv("unknown_verb"))]),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_cache::memory::BlockId;
    use laiath_cache::radix::{PrefixEntry, PrefixMeta, Tier};
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    fn make_entry(token_len: usize, blocks: Vec<BlockId>, kv_bytes: usize) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes,
                ..Default::default()
            },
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

    /// Full hook set (block/gdn/disk release + kv spill), modeled on
    /// `radix_demote_path_test.rs`'s `install_hooks`. Accepts everything.
    fn install_hooks(tree: &RadixTree) {
        tree.set_block_release_hook(Some(Box::new(move |_ids: &HashSet<BlockId>, _mtp| {})));
        tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
        tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));
        let next_id = Arc::new(Mutex::new(0u64));
        tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            let mut n = next_id.lock().unwrap_or_else(|e| e.into_inner());
            let id = *n;
            *n += 1;
            Some(laiath_cache::radix::DiskId(id))
        })));
    }

    /// G-1 regression fixture: `install_hooks` PLUS a real `KvHostSpillCallback`
    /// (ADR `docs/architecture/adr-host-kv-tier.md` §3.3/§8 Wave 3/G-1) that
    /// accepts every request with a monotone `HostBlobId`, and its matching
    /// `HostReleaseCallback`. Used to prove the explicit `cache_session_verbs`
    /// demote verbs actually TRY the host tier first now (not just that the
    /// standalone `RadixTree::demote_path_kv_to_host` works in isolation,
    /// which Wave 3's own tests already cover).
    fn install_hooks_with_host(tree: &RadixTree) {
        install_hooks(tree);
        let next_host_id = Arc::new(Mutex::new(0u64));
        tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            let mut n = next_host_id.lock().unwrap_or_else(|e| e.into_inner());
            let id = *n;
            *n += 1;
            Some(laiath_cache::radix::HostBlobId(id))
        })));
        tree.set_host_release_hook(Some(Box::new(move |_ids| {})));
    }

    // -- 1 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn set_priority_twice_is_refcount_neutral() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![80u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 1))
        );

        assert_eq!(
            set_session_priority(&tree, h, PrefixMeta::PRIO_HIGH, now),
            Some(1)
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 1))
        );

        assert_eq!(
            set_session_priority(&tree, h, PrefixMeta::PRIO_HIGH, now),
            Some(1)
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 1))
        );

        release_session(&tree, h, now);
    }

    // -- 2 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attach_same_path_twice_holds_exactly_one_ref() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![81u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            attach_path(&tree, h, &path, now),
            AttachOutcome::AlreadyAttached
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 1))
        );
        let snapshot = cache_session::session_snapshot(h, now).unwrap();
        assert_eq!(snapshot.token_paths.len(), 1);

        release_session(&tree, h, now);
    }

    // -- 2b (F4 regression) --
    // A Duplicate attach's rollback release can be the path's ONLY ref
    // (registry-side bookkeeping already lists the path via drift, but the
    // radix entry's session_ref is 0 -- simulated here with
    // set_token_paths_for_test), so the rollback's release_session_ref
    // observes ReleasedLast and would otherwise unconditionally reset
    // priority to PRIO_NORMAL, wiping out the HIGH this same acquire call
    // itself just fetch_max'd in. attach_path's rollback must restore it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn duplicate_attach_rollback_restores_priority_it_just_raised() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![82u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(PrefixMeta::PRIO_HIGH, None, now).unwrap();

        // Drift: h's registry bookkeeping already lists `path`, but the
        // radix entry has never actually been acquired (session_ref == 0).
        assert!(cache_session::set_token_paths_for_test(h, vec![path.clone()]));
        assert_eq!(tree.session_ref_for_test(&path), Some((PrefixMeta::PRIO_NORMAL, 0)));

        // acquire(0->1, priority -> HIGH) -> record_path sees `path` already
        // listed -> Duplicate -> rollback release observes 1->0 ==
        // ReleasedLast.
        assert_eq!(
            attach_path(&tree, h, &path, now),
            AttachOutcome::AlreadyAttached
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 0)),
            "the rollback's ReleasedLast must not silently undo the priority \
             this same call just raised"
        );

        cache_session::close_session(h, now);
    }

    // -- 3 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_session_nets_ref_back_to_zero() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![82u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        let report = release_session(&tree, h, now);
        assert_eq!(report.closed, CloseOutcome::MarkedPendingCleanup);
        assert_eq!(report.drain.paths, 1);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    // -- 4 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn set_priority_then_release_nets_to_zero() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![83u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        for _ in 0..3 {
            assert_eq!(
                set_session_priority(&tree, h, PrefixMeta::PRIO_HIGH, now),
                Some(1)
            );
        }
        // Mid-state assertion, NOT decoration: `set_session_priority` now
        // calls `raise_path_priority`, which never reads or writes
        // `session_ref` at all — so the refcount here is not "net zero
        // after a round trip" but literally untouched by all three calls.
        // Asserting PRIO_HIGH here proves the raise actually ran; asserting
        // the refcount is still exactly the one `attach_path` ref proves
        // `set_session_priority` never perturbed it.
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 1)),
            "three priority calls must raise priority and never touch the one attach ref"
        );
        let report = release_session(&tree, h, now);
        assert_eq!(report.drain.paths, 1);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    // -- 5 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn two_sessions_sharing_a_path_release_independently() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![84u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h1 = cache_session::open_session(0, None, now).unwrap();
        let h2 = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h1, &path, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h2, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 2))
        );

        assert_eq!(
            set_session_priority(&tree, h1, PrefixMeta::PRIO_HIGH, now),
            Some(1)
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 2))
        );

        let r1 = release_session(&tree, h1, now);
        assert_eq!(r1.drain.paths, 1);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 1)),
            "priority stays high while the other session still holds a ref"
        );

        let r2 = release_session(&tree, h2, now);
        assert_eq!(r2.drain.paths, 1);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    // -- 6 --
    /// NOTE on the mechanism, so this test is not read as proving more than
    /// it does: the session IS genuinely `MarkedPendingCleanup` (asserted
    /// below, with a non-empty `token_paths`) at the moment `attach_path` is
    /// called — but `attach_path`'s own leading drain pass then finalizes and
    /// REMOVES it, so the `NotFound` is produced by the removed-handle path,
    /// not by `session_snapshot`'s marked-but-present refusal. That is
    /// correct and is the only reachable behaviour at the verb layer (every
    /// verb drains first). The registry-level "marked but still present"
    /// refusal is covered directly in `cache_session.rs` by
    /// `record_path_refuses_a_marked_session` /
    /// `raise_session_priority_refuses_a_marked_session`.
    ///
    /// What this test does prove: attaching against a draining/gone handle
    /// takes NO ref on the new path (no leak), and the drain still released
    /// the old one.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attach_to_draining_session_takes_no_ref() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let existing = vec![85u32];
        let new_path = vec![86u32];
        tree.insert(&existing, make_entry(1, vec![1], 50));
        tree.insert(&new_path, make_entry(1, vec![2], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(
            attach_path(&tree, h, &existing, now),
            AttachOutcome::Attached
        );
        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        // Precondition guard: the ref on `existing` is still held, so the
        // marked entry still has a non-empty `token_paths` and has not been
        // drained/removed yet. Asserted without perturbing registry state
        // (a `pending_cleanup()` probe here would itself TAKE the paths).
        assert_eq!(
            tree.session_ref_for_test(&existing),
            Some((PrefixMeta::PRIO_NORMAL, 1)),
            "precondition: the marked session still holds its ref pre-attach"
        );

        let outcome = attach_path(&tree, h, &new_path, now);
        assert_eq!(outcome, AttachOutcome::NotFound);
        assert_eq!(
            tree.session_ref_for_test(&new_path),
            Some((PrefixMeta::PRIO_NORMAL, 0)),
            "attach must take no ref on the new path when the session is draining/gone"
        );
        // `existing`'s ref was released as a side effect of `attach_path`'s
        // own leading drain pass (h was already marked pending_cleanup).
        assert_eq!(
            tree.session_ref_for_test(&existing),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    // -- 7 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attach_path_with_no_radix_entry_records_nothing() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        let outcome = attach_path(&tree, h, &[99u32], now);
        assert_eq!(outcome, AttachOutcome::NoEntry);
        let snapshot = cache_session::session_snapshot(h, now).unwrap();
        assert!(snapshot.token_paths.is_empty());

        release_session(&tree, h, now);
    }

    // -- 8 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_releases_unpins_and_demotes_each_path() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        tree.set_pin_budget_bytes(1_000_000);
        let path = vec![1u32, 2, 3];
        tree.insert(&path, make_entry(3, vec![10, 11], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.pin_with_ttl(&path, Duration::from_secs(60)),
            PinOutcome::Pinned
        );

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(report.entries, 1);
        assert_eq!(report.paths, 1);
        assert_eq!(report.finalized, 1);
        assert_eq!(report.demoted, 1);

        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
        assert_eq!(tree.pin_state_for_test(&path), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pinned_bytes_for_test(), 0);

        let r = tree.match_prefix_and_lock(&path);
        let e = r.entry.as_ref().expect("router must survive demote");
        assert_eq!(e.meta.tier, Tier::OnDisk);
        tree.unlock(&r);

        let second = cache_session::pending_cleanup(now);
        assert!(
            !second.iter().any(|p| p.handle.0 == h.0),
            "entry must already be finalized"
        );
    }

    // -- 9 --
    /// Sequential double drain. NOTE on what this does and does NOT cover:
    /// the second drain is a no-op here because the FIRST drain already
    /// called `finalize_cleanup`, removing h1's entry — so this test passes
    /// even if `pending_cleanup` cloned `token_paths` instead of taking
    /// them. The take-not-clone contract (the case where a drain is
    /// in-flight and has claimed the paths but not yet finalized) is
    /// covered separately by
    /// `drain_after_another_drain_claimed_the_paths_does_not_re_release`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn double_drain_does_not_double_release() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let path = vec![5u32, 6, 7];
        tree.insert(&path, make_entry(3, vec![20], 50));
        let now = Instant::now();
        let h1 = cache_session::open_session(0, None, now).unwrap();
        let h2 = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h1, &path, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h2, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 2))
        );

        assert_eq!(
            cache_session::close_session(h1, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let r1 = drain_pending_cleanup(&tree, now);
        assert_eq!(r1.paths, 1);
        let r2 = drain_pending_cleanup(&tree, now);
        assert_eq!(r2.entries, 0, "h1 was already finalized by the first drain");

        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 1)),
            "h2's ref must survive; h1's release must not have double-fired"
        );

        release_session(&tree, h2, now);
    }

    // -- 9b --
    /// The take-not-clone contract that `double_drain_does_not_double_release`
    /// cannot reach: an in-flight drain has already CLAIMED a marked
    /// session's `token_paths` (via `pending_cleanup`) but has not yet
    /// finalized the entry. A second, concurrent `drain_pending_cleanup`
    /// must see the entry with an EMPTY path list and release NOTHING —
    /// `release_session_ref` is a refcount decrement, not idempotent, so a
    /// re-release here would corrupt a path still shared with a live
    /// session.
    ///
    /// Fails if `pending_cleanup` cloned instead of took: the second drain
    /// would then see h1's paths again and decrement the shared path a
    /// second time.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_after_another_drain_claimed_the_paths_does_not_re_release() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let path = vec![11u32, 12];
        tree.insert(&path, make_entry(2, vec![21], 50));
        let now = Instant::now();
        let h1 = cache_session::open_session(0, None, now).unwrap();
        let h2 = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h1, &path, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h2, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 2))
        );

        assert_eq!(
            cache_session::close_session(h1, now),
            CloseOutcome::MarkedPendingCleanup
        );

        // Stand in for a drain that is mid-flight: it has taken the paths
        // and owns the release work, but has not called `finalize_cleanup`.
        let claimed = cache_session::pending_cleanup(now);
        let claimed_paths: Vec<Vec<u32>> = claimed
            .into_iter()
            .filter(|p| p.handle.0 == h1.0)
            .flat_map(|p| p.token_paths)
            .collect();
        assert_eq!(
            claimed_paths,
            vec![path.clone()],
            "the claimer must own h1's one path"
        );

        // The racing drain: entry still marked and still present, but its
        // paths are already claimed, so there is nothing left to release.
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(
            report.entries, 1,
            "h1's entry is still present and still marked"
        );
        assert_eq!(
            report.paths, 0,
            "its paths were already claimed by the in-flight drain"
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 2)),
            "neither ref may be released by a drain that claimed no paths"
        );

        // The claimer now completes its own release work. `Released`, NOT
        // `ReleasedLast`: h2's ref is still live, so this must not authorize
        // an unpin/demote. Asserted rather than discarded so a primitive
        // that mis-reported this as `ReleasedLast` (the F1 bug class) is
        // caught here too.
        for p in &claimed_paths {
            assert_eq!(
                tree.release_session_ref(p),
                ReleaseRefOutcome::Released,
                "a shared path's non-final release must not report ReleasedLast"
            );
        }
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 1))
        );

        release_session(&tree, h2, now);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    // -- 10 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_order_unpins_before_demote() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        tree.set_pin_budget_bytes(1_000_000);
        let path = vec![9u32, 9, 9];
        tree.insert(&path, make_entry(3, vec![30], 80));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.pin_with_ttl(&path, Duration::from_secs(60)),
            PinOutcome::Pinned
        );
        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );

        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(
            report.demoted, 1,
            "unpin must precede demote so the demote actually succeeds"
        );
        assert_eq!(report.demote_refused, 0);

        let r = tree.match_prefix_and_lock(&path);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::OnDisk);
        tree.unlock(&r);
    }

    // -- 10b (R2) --
    /// When the background demote worker is "ready" (simulated here without
    /// actually spawning a thread — the test drives the queue itself via
    /// `run_demote_queue_once`), `drain_pending_cleanup`'s `ReleasedLast` arm
    /// must defer the actual NVMe write onto the queue instead of demoting
    /// inline: `unpin` still runs inline (refcount/pin state settle
    /// immediately), but the tier stays `Resident` until the queue is
    /// explicitly drained.
    ///
    /// The "ready" flag is a process-global, so it MUST be reset even when an
    /// assertion below panics: `drain_guard`'s lock is poison-tolerant
    /// (`unwrap_or_else(into_inner)`), so a panic here would otherwise leave
    /// every subsequent drain test taking the queued path and failing its
    /// inline-`demoted` count. RAII, not a trailing statement.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_is_queued_when_the_worker_is_ready() {
        struct ReadyReset;
        impl Drop for ReadyReset {
            fn drop(&mut self) {
                set_demote_worker_ready_for_test(false);
                clear_demote_queue_for_test();
            }
        }

        let _g = cache_session::tests::drain_guard();
        clear_demote_queue_for_test();
        set_demote_worker_ready_for_test(true);
        // Declared AFTER `_g` so it runs BEFORE the drain lock is released.
        let _ready_reset = ReadyReset;

        let tree = RadixTree::new();
        install_hooks(&tree);
        tree.set_pin_budget_bytes(1_000_000);
        let path = vec![95u32, 96, 97];
        tree.insert(&path, make_entry(3, vec![10, 11], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.pin_with_ttl(&path, Duration::from_secs(60)),
            PinOutcome::Pinned
        );

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );

        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(report.demote_queued, 1);
        assert_eq!(report.demoted, 0);
        assert_eq!(report.demote_refused, 0);
        // unpin ran inline: pin state is already released.
        assert_eq!(tree.pin_state_for_test(&path), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pinned_bytes_for_test(), 0);
        // demote has NOT happened yet: tier is still Resident.
        let r = tree.match_prefix_and_lock(&path);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Resident);
        tree.unlock(&r);

        let (demoted, refused) = run_demote_queue_once(&tree);
        assert_eq!((demoted, refused), (1, 0));
        let r = tree.match_prefix_and_lock(&path);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::OnDisk);
        tree.unlock(&r);
        // `_ready_reset` clears READY + the queue on scope exit.
    }

    // -- 10c (G-NEW-N(c)) --
    /// `DrainReport` is structurally blind to a demote that was QUEUED
    /// (`demote_queued += 1`) and only later REFUSED once the background
    /// worker actually attempts it — by then the report has already been
    /// returned to its caller. This test proves the cumulative
    /// `background_demote_refused_total()` counter picks up exactly that
    /// refusal, closing the observability gap: a caller/tool can combine a
    /// `DrainReport`'s own (same-call) `demote_refused` with this
    /// process-wide async counter to see the full picture.
    ///
    /// The refusal is produced via the SAME benign race `try_queue_demote`'s
    /// own doc comment already documents (a path re-pinned between push and
    /// pop): re-pinning after the queued drain, before running the queue,
    /// makes `demote_path_kv_to_disk` return `Pinned` when the worker
    /// finally processes it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn background_worker_refusal_is_visible_via_cumulative_counter() {
        struct ReadyReset;
        impl Drop for ReadyReset {
            fn drop(&mut self) {
                set_demote_worker_ready_for_test(false);
                clear_demote_queue_for_test();
                reset_background_demote_totals_for_test();
            }
        }

        let _g = cache_session::tests::drain_guard();
        clear_demote_queue_for_test();
        reset_background_demote_totals_for_test();
        set_demote_worker_ready_for_test(true);
        // Declared AFTER `_g` so it runs BEFORE the drain lock is released.
        let _ready_reset = ReadyReset;

        let tree = RadixTree::new();
        install_hooks(&tree);
        tree.set_pin_budget_bytes(1_000_000);
        let path = vec![201u32, 202];
        tree.insert(&path, make_entry(2, vec![50], 60));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(
            report.demote_queued, 1,
            "the demote must be deferred onto the background worker, not \
             performed inline"
        );
        assert_eq!(
            report.demote_refused, 0,
            "the report returned to THIS call cannot know about a refusal \
             that hasn't happened yet -- that is exactly the gap this test \
             closes via the cumulative counter below"
        );

        // Race the queued demote: re-pin before the worker processes it.
        assert_eq!(
            tree.pin_with_ttl(&path, Duration::from_secs(60)),
            PinOutcome::Pinned
        );

        assert_eq!(background_demote_refused_total(), 0);
        let (demoted, refused) = run_demote_queue_once(&tree);
        assert_eq!((demoted, refused), (0, 1));
        assert_eq!(
            background_demote_refused_total(), 1,
            "the worker's refusal must be visible via the cumulative counter \
             even though the DrainReport that queued this demote already \
             returned demote_queued=1, not demote_refused=1"
        );
        assert_eq!(background_demote_demoted_total(), 0);
        // `_ready_reset` clears READY + the queue + the counters on scope exit.
    }

    // -- 11 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expired_session_is_drained_by_the_next_verb() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let path = vec![21u32, 22];
        tree.insert(&path, make_entry(2, vec![40], 60));
        let t0 = Instant::now();
        let short_ttl = Duration::from_millis(1);
        let h = cache_session::open_session(0, Some(short_ttl), t0).unwrap();
        assert_eq!(attach_path(&tree, h, &path, t0), AttachOutcome::Attached);

        // A different handle: its own verb call carries a `now` far enough in
        // the future that `h`'s TTL has long since elapsed.
        let other = cache_session::open_session(0, None, t0).unwrap();
        let t_future = t0 + Duration::from_secs(3600);
        let report = drain_pending_cleanup(&tree, t_future);
        assert_eq!(
            report.paths, 1,
            "the expired session's path must have been swept and drained"
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );

        let _ = cache_session::close_session(other, t_future);
    }

    // -- 12 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_session_pins_every_path() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let p1 = vec![30u32];
        let p2 = vec![31u32];
        let p3 = vec![32u32];
        tree.insert(&p1, make_entry(1, vec![1], 100));
        tree.insert(&p2, make_entry(1, vec![2], 100));
        tree.insert(&p3, make_entry(1, vec![3], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, Some(Duration::from_secs(60)), now).unwrap();
        assert_eq!(attach_path(&tree, h, &p1, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p2, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p3, now), AttachOutcome::Attached);

        let outcome = pin_session(&tree, 10_000, h, None, PinMode::FastHierarchy, now);
        assert_eq!(
            outcome,
            PinSessionOutcome::Pinned {
                pinned: 3,
                refreshed: 0,
                skipped: 0
            }
        );
    }

    // docs/architecture/adr-pin-device-only.md §6 / audit gap G-5 (extended):
    // exercises `pin_session`'s `PinMode::DeviceOnly` threading end-to-end
    // through `ensure_device_pin_budget`'s env-var read — the one path
    // `reset_device_pin_budget_latch_for_test` exists for. Serialized under
    // `drain_guard` (same convention as every other `pin_session` test in
    // this module) because `LAIATH_DEVICE_PIN_BUDGET_BYTES` and the
    // one-shot latch are both process-global.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_session_device_only_pins_every_path_hard() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        reset_device_pin_budget_latch_for_test();
        unsafe {
            std::env::set_var("LAIATH_DEVICE_PIN_BUDGET_BYTES", "10000");
        }
        let tree = RadixTree::new();
        install_hooks(&tree);
        let p1 = vec![33u32];
        let p2 = vec![34u32];
        tree.insert(&p1, make_entry(1, vec![4], 100));
        tree.insert(&p2, make_entry(1, vec![5], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, Some(Duration::from_secs(60)), now).unwrap();
        assert_eq!(attach_path(&tree, h, &p1, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p2, now), AttachOutcome::Attached);

        let outcome = pin_session(&tree, 10_000, h, None, PinMode::DeviceOnly, now);
        assert_eq!(
            outcome,
            PinSessionOutcome::Pinned {
                pinned: 2,
                refreshed: 0,
                skipped: 0
            }
        );
        assert_eq!(
            tree.pin_state_for_test(&p1),
            Some(PrefixMeta::PIN_DEVICE_ONLY)
        );
        assert_eq!(
            tree.pin_state_for_test(&p2),
            Some(PrefixMeta::PIN_DEVICE_ONLY)
        );

        unsafe {
            std::env::remove_var("LAIATH_DEVICE_PIN_BUDGET_BYTES");
        }
    }

    // -- 13 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_session_refuses_without_any_ttl() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let path = vec![40u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        let outcome = pin_session(&tree, 10_000, h, None, PinMode::FastHierarchy, now);
        assert_eq!(outcome, PinSessionOutcome::MissingTtl);
    }

    // -- 14 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_session_over_budget_rolls_back_this_calls_pins() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let p1 = vec![50u32];
        let p2 = vec![51u32];
        let p3 = vec![52u32];
        tree.insert(&p1, make_entry(1, vec![1], 100));
        tree.insert(&p2, make_entry(1, vec![2], 100));
        tree.insert(&p3, make_entry(1, vec![3], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, Some(Duration::from_secs(60)), now).unwrap();
        assert_eq!(attach_path(&tree, h, &p1, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p2, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p3, now), AttachOutcome::Attached);

        // 30% (default) of 800 == 240: covers exactly 2 of the 3 equally-sized
        // (100-byte) paths, not all 3.
        let outcome = pin_session(&tree, 800, h, None, PinMode::FastHierarchy, now);
        assert_eq!(
            outcome,
            PinSessionOutcome::OverBudget {
                requested: 100,
                pinned: 200,
                budget: 240
            }
        );
        assert_eq!(
            tree.pinned_bytes_for_test(),
            0,
            "rollback must restore pre-call accounting"
        );
        for p in [&p1, &p2, &p3] {
            assert_eq!(
                tree.pin_state_for_test(p),
                Some(PrefixMeta::PIN_NONE),
                "no path left half-pinned"
            );
        }
    }

    // -- 14b --
    /// The other half of the rollback contract: `OverBudget` rolls back only
    /// the pins THIS CALL created (`PinOutcome::Pinned`). A pin that existed
    /// BEFORE the call — which `pin_with_ttl` reports as `Refreshed` — was
    /// not created by us, so it must survive the rollback untouched.
    ///
    /// Fails if the `Refreshed` arm were also collected into `newly_pinned`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_session_over_budget_leaves_pre_existing_pins_alone() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let pre = vec![53u32];
        let p2 = vec![54u32];
        let p3 = vec![55u32];
        tree.insert(&pre, make_entry(1, vec![1], 100));
        tree.insert(&p2, make_entry(1, vec![2], 100));
        tree.insert(&p3, make_entry(1, vec![3], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, Some(Duration::from_secs(60)), now).unwrap();
        // Attach order fixes the iteration order of `snapshot.token_paths`.
        assert_eq!(attach_path(&tree, h, &pre, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p2, now), AttachOutcome::Attached);
        assert_eq!(attach_path(&tree, h, &p3, now), AttachOutcome::Attached);

        // Pin `pre` BEFORE the verb call, under a generous budget, so the
        // verb sees it as `Refreshed` rather than `Pinned`. `ensure_pin_budget`
        // inside `pin_session` then overwrites this budget with 240.
        tree.set_pin_budget_bytes(1_000_000);
        assert_eq!(
            tree.pin_with_ttl(&pre, Duration::from_secs(60)),
            PinOutcome::Pinned
        );
        let bytes_before = tree.pinned_bytes_for_test();
        assert_eq!(bytes_before, 100);

        // 30% (default) of 800 == 240: `pre` refreshes (no new charge, still
        // 100), `p2` newly pins (200), `p3` would reach 300 > 240 -> OverBudget.
        let outcome = pin_session(&tree, 800, h, None, PinMode::FastHierarchy, now);
        assert_eq!(
            outcome,
            PinSessionOutcome::OverBudget {
                requested: 100,
                pinned: 200,
                budget: 240
            }
        );

        assert_eq!(
            tree.pin_state_for_test(&pre),
            Some(PrefixMeta::PIN_GPU_RESIDENT),
            "a pin that pre-dated this call must NOT be rolled back"
        );
        assert_eq!(tree.pin_state_for_test(&p2), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pin_state_for_test(&p3), Some(PrefixMeta::PIN_NONE));
        assert_eq!(
            tree.pinned_bytes_for_test(),
            bytes_before,
            "accounting must return to EXACTLY its pre-call value, not to zero"
        );
    }

    // -- 15 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_session_skips_non_resident_paths() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let resident = vec![60u32];
        let demoted = vec![61u32];
        tree.insert(&resident, make_entry(1, vec![1], 100));
        tree.insert(&demoted, make_entry(1, vec![2], 100));
        assert_eq!(
            tree.demote_path_kv_to_disk(&demoted),
            DemoteOutcome::Demoted
        );

        let now = Instant::now();
        let h = cache_session::open_session(0, Some(Duration::from_secs(60)), now).unwrap();
        assert_eq!(
            attach_path(&tree, h, &resident, now),
            AttachOutcome::Attached
        );
        assert_eq!(
            attach_path(&tree, h, &demoted, now),
            AttachOutcome::Attached
        );

        let outcome = pin_session(&tree, 10_000, h, None, PinMode::FastHierarchy, now);
        assert_eq!(
            outcome,
            PinSessionOutcome::Pinned {
                pinned: 1,
                refreshed: 0,
                skipped: 1
            }
        );
    }

    // -- 16 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_session_refuses_pinned_paths_and_keeps_session_open() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        tree.set_pin_budget_bytes(1_000_000);
        let path = vec![70u32];
        tree.insert(&path, make_entry(1, vec![1], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.pin_with_ttl(&path, Duration::from_secs(60)),
            PinOutcome::Pinned
        );
        let before_ref = tree.session_ref_for_test(&path);

        let report = demote_session(&tree, h, now).unwrap();
        assert_eq!(
            report,
            DemoteReport {
                demoted: 0,
                pinned_refused: 1,
                declined: 0,
                no_offload: 0,
                deferred: 0
            }
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            before_ref,
            "demote must not touch refs"
        );
        assert!(
            cache_session::session_snapshot(h, now).is_some(),
            "session must stay open"
        );

        tree.unpin(&path);
        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let _ = drain_pending_cleanup(&tree, now);
    }

    // -- 17 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_session_without_offload_reports_no_offload() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        // Deliberately no hooks installed at all.
        let path = vec![71u32];
        tree.insert(&path, make_entry(1, vec![1], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        let report = demote_session(&tree, h, now).unwrap();
        assert_eq!(
            report,
            DemoteReport {
                demoted: 0,
                pinned_refused: 0,
                declined: 0,
                no_offload: 1,
                deferred: 0
            }
        );

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let _ = drain_pending_cleanup(&tree, now);
    }

    // -- 17b -- (G-1 regression: real eviction call site wired to host tier)
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_session_uses_host_tier_when_a_host_hook_is_installed() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks_with_host(&tree);
        let path = vec![72u32];
        tree.insert(&path, make_entry(1, vec![1], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        let report = demote_session(&tree, h, now).unwrap();
        assert_eq!(
            report,
            DemoteReport {
                demoted: 1,
                pinned_refused: 0,
                declined: 0,
                no_offload: 0,
                deferred: 0
            }
        );
        // The point of this test: the REAL verb (`demote_session`, which
        // production drives via `cache_control_dispatch`'s `DemoteSession`
        // variant) must land the entry `HostResident`, not `OnDisk` — proving
        // the G-1 wiring at this call site is real, not just that the
        // standalone `RadixTree::demote_path_kv_to_host` works when called
        // directly (already covered by `radix_host_demote_test.rs`).
        let r = tree.match_prefix_and_lock(&path);
        let tier = r.entry.as_ref().unwrap().meta.tier;
        tree.unlock(&r);
        assert_eq!(
            tier,
            Tier::HostResident,
            "demote_session must try the host tier FIRST when a host hook is installed"
        );

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let _ = drain_pending_cleanup(&tree, now);
    }

    // -- 17c -- (G-1 regression, drain path variant of -- 17b --)
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_pending_cleanup_uses_host_tier_when_a_host_hook_is_installed() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks_with_host(&tree);
        let path = vec![73u32];
        tree.insert(&path, make_entry(1, vec![1], 100));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(report.demoted, 1, "the ReleasedLast path must demote via the host tier");

        let r = tree.match_prefix_and_lock(&path);
        let tier = r.entry.as_ref().unwrap().meta.tier;
        tree.unlock(&r);
        assert_eq!(
            tier,
            Tier::HostResident,
            "drain_pending_cleanup must try the host tier FIRST when a host hook is installed"
        );
    }

    // -- 18 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_session_on_pathless_session_removes_it() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        let report = release_session(&tree, h, now);
        assert_eq!(report.closed, CloseOutcome::Removed);
        assert_eq!(report.drain, DrainReport::default());
    }

    // -- 19 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn unknown_handle_never_panics_in_any_verb() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let now = Instant::now();
        let bogus = CacheSessionHandle(u64::MAX);
        assert_eq!(
            pin_session(
                &tree,
                10_000,
                bogus,
                Some(Duration::from_secs(1)),
                PinMode::FastHierarchy,
                now
            ),
            PinSessionOutcome::NotFound
        );
        assert_eq!(
            set_session_priority(&tree, bogus, PrefixMeta::PRIO_HIGH, now),
            None
        );
        assert_eq!(demote_session(&tree, bogus, now), None);
        let report = release_session(&tree, bogus, now);
        assert_eq!(report.closed, CloseOutcome::NotFound);
        assert_eq!(
            attach_path(&tree, bogus, &[1u32, 2], now),
            AttachOutcome::NotFound
        );
    }

    // -- 20 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_pin_budget_is_one_shot() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        ensure_pin_budget(&tree, 10_000);

        tree.insert(&[1u32], make_entry(1, vec![1], 900));
        assert_eq!(
            tree.pin_with_ttl(&[1u32], Duration::from_secs(10)),
            PinOutcome::Pinned,
            "30% of 10_000 == 3_000, enough to cover 900 bytes"
        );
        tree.unpin(&[1u32]);

        // A very different total on a second call must not change the
        // already-configured budget.
        ensure_pin_budget(&tree, 1);
        tree.insert(&[2u32], make_entry(1, vec![2], 900));
        assert_eq!(
            tree.pin_with_ttl(&[2u32], Duration::from_secs(10)),
            PinOutcome::Pinned,
            "second call must have been a no-op; budget must still be 3_000"
        );
    }

    // -- pin budget --
    /// Base = kv + gdn + host (SSD absent) and the `LAIATH_PIN_BUDGET_PCT`
    /// rows: unset -> 30, 1, 90; invalid 0 / 91 / abc -> 30.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier,A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_budget_base_and_pct_rows() {
        let _guard = cache_session::tests::drain_guard();
        assert_eq!(pin_budget_base_bytes(1_000, 200, 30), 1_230);
        assert_eq!(pin_budget_base_bytes(u64::MAX, 1, 1), u64::MAX);

        // Probe the configured budget through an oversized pin's OverBudget.
        let budget_for = |pct: Option<&str>| -> usize {
            reset_pin_budget_latch_for_test();
            // SAFETY: serialised by `drain_guard`.
            unsafe {
                match pct {
                    Some(v) => std::env::set_var("LAIATH_PIN_BUDGET_PCT", v),
                    None => std::env::remove_var("LAIATH_PIN_BUDGET_PCT"),
                }
            }
            let tree = RadixTree::new();
            ensure_pin_budget(&tree, 10_000);
            tree.insert(&[9u32], make_entry(1, vec![1], 1_000_000));
            match tree.pin_with_ttl(&[9u32], Duration::from_secs(10)) {
                PinOutcome::OverBudget { budget, .. } => budget,
                other => panic!("expected OverBudget, got {other:?}"),
            }
        };
        let rows: [(Option<&str>, usize); 6] = [
            (None, 3_000),
            (Some("1"), 100),
            (Some("90"), 9_000),
            (Some("0"), 3_000),
            (Some("91"), 3_000),
            (Some("abc"), 3_000),
        ];
        for (pct, want) in rows {
            assert_eq!(budget_for(pct), want, "pct={pct:?}");
        }
        // SAFETY: serialised by `drain_guard`.
        unsafe { std::env::remove_var("LAIATH_PIN_BUDGET_PCT") };
        reset_pin_budget_latch_for_test();
    }

    // -- 21 --
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ensure_pin_budget_with_zero_pool_stays_fail_closed_and_keeps_the_latch() {
        let _guard = cache_session::tests::drain_guard();
        reset_pin_budget_latch_for_test();
        let tree = RadixTree::new();
        tree.insert(&[3u32], make_entry(1, vec![1], 100));

        ensure_pin_budget(&tree, 0);
        assert_eq!(
            tree.pin_with_ttl(&[3u32], Duration::from_secs(10)),
            PinOutcome::OverBudget {
                requested: 100,
                pinned: 0,
                budget: 0
            },
            "budget must stay 0 -- the zero call must not have consumed the latch incorrectly"
        );

        // The latch was NOT consumed by the zero-pool call -- a later real
        // call still configures it correctly.
        ensure_pin_budget(&tree, 10_000);
        assert_eq!(
            tree.pin_with_ttl(&[3u32], Duration::from_secs(10)),
            PinOutcome::Pinned,
            "a later non-zero call must still be able to configure the budget"
        );
    }

    // -- 22 (F1 regression) --
    /// The bug this proves fixed: `drain_pending_cleanup` used to call
    /// `unpin`+`demote_path_kv_to_disk` unconditionally after
    /// `release_session_ref`, even when another session's ref on the SAME
    /// shared path was still live. Two sessions attach the same path (so
    /// `session_ref == 2`); one of them pins it. Draining the OTHER,
    /// non-pinning session must leave the survivor's pin/tier/budget
    /// completely untouched (`shared_retained == 1`, `demoted == 0`,
    /// `demote_refused == 0`). Only once the SURVIVING session is later
    /// drained too (bringing `session_ref` to 0, a genuine `ReleasedLast`)
    /// does the path actually get unpinned and demoted.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_of_non_pinning_session_leaves_shared_pinned_path_untouched() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        tree.set_pin_budget_bytes(1_000_000);
        let path = vec![90u32];
        tree.insert(&path, make_entry(1, vec![1], 100));
        let now = Instant::now();

        let pinner = cache_session::open_session(0, None, now).unwrap();
        let other = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(
            attach_path(&tree, pinner, &path, now),
            AttachOutcome::Attached
        );
        assert_eq!(
            attach_path(&tree, other, &path, now),
            AttachOutcome::Attached
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 2))
        );
        assert_eq!(
            tree.pin_with_ttl(&path, Duration::from_secs(60)),
            PinOutcome::Pinned
        );
        let pinned_bytes_before = tree.pinned_bytes_for_test();
        assert_eq!(pinned_bytes_before, 100);

        // Close and drain the NON-pinning session first.
        assert_eq!(
            cache_session::close_session(other, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(report.paths, 1);
        assert_eq!(
            report.shared_retained, 1,
            "the surviving session's ref must gate off unpin/demote"
        );
        assert_eq!(report.demoted, 0);
        assert_eq!(report.demote_refused, 0);

        // Survivor's pin, tier, and budget charge are exactly as before.
        assert_eq!(
            tree.pin_state_for_test(&path),
            Some(PrefixMeta::PIN_GPU_RESIDENT),
            "the surviving session's pin must not be touched by the other session's drain"
        );
        assert_eq!(tree.pinned_bytes_for_test(), pinned_bytes_before);
        let r = tree.match_prefix_and_lock(&path);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Resident);
        tree.unlock(&r);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 1)),
            "one ref remains: the surviving session's"
        );

        // Now close and drain the SURVIVING session — this is the genuine
        // last release, and only now must unpin+demote actually fire.
        assert_eq!(
            cache_session::close_session(pinner, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report2 = drain_pending_cleanup(&tree, now);
        assert_eq!(report2.paths, 1);
        assert_eq!(report2.demoted, 1, "the true last release must demote");
        assert_eq!(report2.shared_retained, 0);
        assert_eq!(tree.pin_state_for_test(&path), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pinned_bytes_for_test(), 0);
    }

    // -- 23 (F3 regression) --
    /// The bug this proves fixed: the old `set_session_priority` raised
    /// priority via `acquire_session_ref` + `release_session_ref`. If the
    /// entry's `session_ref` was already 0 at acquire time (reachable via
    /// the documented insert-overwrite re-finalize drift), the paired
    /// release observes a 1->0 transition and RESETS priority back to
    /// `PRIO_NORMAL`, undoing the raise it was supposed to perform. This
    /// test simulates that drift directly (re-inserting a fresh entry at
    /// the same path zeroes `session_ref`) and proves the fixed
    /// `raise_path_priority`-based implementation actually raises and KEEPS
    /// the priority.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn set_priority_survives_the_refinalize_drift() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![91u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 1))
        );

        // Simulate the re-finalize drift: a fresh entry is installed at the
        // exact same path, replacing the metadata and zeroing session_ref,
        // while `h`'s registry-side bookkeeping still lists this path.
        // Insert-overwrite carries `session_ref`, so the
        // drift is reproduced by releasing the tree-side ref directly.
        let _ = tree.release_session_ref(&path);
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_NORMAL, 0)),
            "precondition: the drift has zeroed session_ref"
        );

        let result = set_session_priority(&tree, h, PrefixMeta::PRIO_HIGH, now);
        assert_eq!(result, Some(1));
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 0)),
            "priority must be raised and KEPT despite session_ref being 0 -- \
             the old acquire+release trick would have reset this back to \
             PRIO_NORMAL"
        );

        // ...and it STAYS raised: draining `h` now hits the `NoRefHeld` arm
        // (session_ref is already 0), which must tally only and touch
        // nothing — no priority reset, no unpin, no demote. This is the
        // only coverage of the `no_ref_held` arm.
        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(report.paths, 1);
        assert_eq!(report.no_ref_held, 1, "session_ref was already 0");
        assert_eq!(report.shared_retained, 0);
        assert_eq!(report.not_found, 0);
        assert_eq!(report.demoted, 0);
        assert_eq!(
            report.demote_refused, 0,
            "the NoRefHeld arm must not even attempt a demote"
        );
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 0)),
            "the NoRefHeld arm must not reset the raised priority"
        );
    }

    // -- 25 --
    /// The `not_found` drain arm: a session's registry-side `token_paths`
    /// lists a path that has no exact-match radix entry at all (reachable
    /// whenever the entry is evicted while the session still lists it).
    /// The drain must tally it and do nothing else — in particular it must
    /// not attempt an unpin/demote, which is what the pre-fix
    /// unconditional code path did on the former bare `false` return.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_of_a_path_with_no_radix_entry_tallies_not_found() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        install_hooks(&tree);
        let gone = vec![93u32];
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        // Deliberately never inserted into the tree.
        assert!(cache_session::set_token_paths_for_test(
            h,
            vec![gone.clone()]
        ));
        assert_eq!(tree.session_ref_for_test(&gone), None);

        assert_eq!(
            cache_session::close_session(h, now),
            CloseOutcome::MarkedPendingCleanup
        );
        let report = drain_pending_cleanup(&tree, now);
        assert_eq!(report.paths, 1);
        assert_eq!(report.not_found, 1);
        assert_eq!(report.no_ref_held, 0);
        assert_eq!(report.shared_retained, 0);
        assert_eq!(report.demoted, 0);
        assert_eq!(
            report.demote_refused, 0,
            "the NotFound arm must not even attempt a demote"
        );
        assert_eq!(report.finalized, 1);
    }

    // -- 24 --
    /// The registry stores priority as an unclamped `u32` high-water mark
    /// (it is D9-gated against knowing `PrefixMeta::PRIO_HIGH` at all, and
    /// `cache_session`'s own tests use 7 and 9), but
    /// `raise_path_priority` `debug_assert!`s `<= PRIO_HIGH`. Passing the
    /// effective priority through unclamped therefore panics every debug
    /// build here, and in release parks the entry as permanently
    /// eviction-immune. The seam must saturate.
    ///
    /// Fails (panics inside `laiath-cache`) if the `.min(PRIO_HIGH)` clamp
    /// in `set_session_priority` is removed.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn set_priority_above_prio_high_saturates_instead_of_panicking() {
        let _guard = cache_session::tests::drain_guard();
        let tree = RadixTree::new();
        let path = vec![92u32];
        tree.insert(&path, make_entry(1, vec![1], 50));
        let now = Instant::now();
        let h = cache_session::open_session(0, None, now).unwrap();
        assert_eq!(attach_path(&tree, h, &path, now), AttachOutcome::Attached);

        // 7 is well above PRIO_HIGH (== 1) and is exactly the kind of value
        // `cache_session::raise_session_priority` happily stores.
        assert_eq!(set_session_priority(&tree, h, 7, now), Some(1));
        assert_eq!(
            tree.session_ref_for_test(&path),
            Some((PrefixMeta::PRIO_HIGH, 1)),
            "an out-of-range request must land on exactly PRIO_HIGH, never above it"
        );

        // The second door onto the same hazard: the REGISTRY still holds the
        // raw 7 (it is a D9-gated unclamped high-water mark), so a later
        // attach on this same session must not replay 7 onto the newly
        // attached path via `acquire_session_ref`'s `fetch_max`.
        let later = vec![94u32];
        tree.insert(&later, make_entry(1, vec![2], 50));
        assert_eq!(attach_path(&tree, h, &later, now), AttachOutcome::Attached);
        assert_eq!(
            tree.session_ref_for_test(&later),
            Some((PrefixMeta::PRIO_HIGH, 1)),
            "attach_path must clamp the stored out-of-range session priority too"
        );

        release_session(&tree, h, now);
    }

    // -----------------------------------------------------------------
    // placement_hints verbs
    // -----------------------------------------------------------------

    mod plan_hints_tests {
        use super::*;
        use crate::plan_hints::{self, HintRequest, HINT_TIER_NONE};
        use abi_stable::nonexhaustive_enum::NonExhaustive;

        fn req(id: &str, tier: u8) -> HintRequest {
            HintRequest {
                plan_id: id.to_string(),
                tier,
                scope: 1,
            }
        }

        /// Two-node path: [1] (kv 100) and [1,2] (kv 200, incremental 100).
        fn two_node_tree() -> Arc<RadixTree> {
            let tree = Arc::new(RadixTree::new());
            install_hooks(&tree);
            tree.insert(&[1u32], make_entry(1, vec![1], 100));
            tree.insert(&[1u32, 2], make_entry(2, vec![1, 2], 200));
            tree
        }

        fn reset() {
            plan_hints::reset_for_test();
            reset_pin_budget_latch_for_test();
        }

        fn dispatch_hint(
            tree: &Arc<RadixTree>,
            base: usize,
            id: &str,
            tier: u8,
        ) -> serde_json::Value {
            let c: RCacheControl = NonExhaustive::new(RCacheControlVariant::PlanHint {
                plan_id: RString::from(id),
                tier,
                scope: 1,
            });
            let out = cache_control_dispatch(Some(tree), base, &c, Instant::now()).unwrap();
            serde_json::from_str(out.payload_json.as_str()).unwrap()
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn retier_up_down_never_unprotected() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let path = [1u32, 2];
            let now = Instant::now();
            for id in ["a", "b"] {
                plan_hints_verbs::admit(&tree, 10_000, &req(id, 2), now);
                plan_hints_verbs::bind_path(&tree, 10_000, id, &path, now);
            }
            let protected = |t: &RadixTree| {
                t.hint_refs_for_test(&path)
                    .iter()
                    .all(|(p2, p3, _)| p2 + p3 > 0)
            };
            assert_eq!(
                tree.hint_refs_for_test(&path),
                vec![(2, 0, false), (2, 0, false)]
            );
            // p2 -> p3 on the shared path.
            let r = plan_hints_verbs::admit(&tree, 10_000, &req("a", 3), now);
            assert_eq!((r.tier_requested, r.tier_applied), (3, 3));
            assert!(protected(&tree));
            assert_eq!(
                tree.hint_refs_for_test(&path),
                vec![(1, 1, true), (1, 1, true)]
            );
            assert_eq!(tree.session_ref_for_test(&path).map(|x| x.1), Some(2));
            // p3 -> p2 back.
            let r = plan_hints_verbs::admit(&tree, 10_000, &req("a", 2), now);
            assert_eq!(r.tier_applied, 2);
            assert!(protected(&tree));
            assert_eq!(
                tree.hint_refs_for_test(&path),
                vec![(2, 0, false), (2, 0, false)]
            );
            assert_eq!(tree.pinned_bytes_for_test(), 0);
            assert_eq!(tree.session_ref_for_test(&path).map(|x| x.1), Some(2));
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn bind_dup_path_and_release_once() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("d", 2), now);
            plan_hints_verbs::admit(&tree, 10_000, &req("e", 1), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "d", &[1, 2], now);
            plan_hints_verbs::bind_path(&tree, 10_000, "d", &[1, 2], now);
            plan_hints_verbs::bind_path(&tree, 10_000, "e", &[1], now);
            assert_eq!(
                tree.session_ref_for_test(&[1, 2]).map(|x| x.1),
                Some(1),
                "duplicate path bound once"
            );
            assert_eq!(tree.session_ref_for_test(&[1]).map(|x| x.1), Some(2));

            let r = plan_hints_verbs::admit(&tree, 10_000, &req("d", 0), now);
            assert_eq!(r.applied, plan_hints_verbs::HintApplied::NoBind);
            assert!(plan_hints::lookup("d").is_none(), "entry removed");
            assert_eq!(
                tree.session_ref_for_test(&[1]).map(|x| x.1),
                Some(1),
                "only d's ref on [1] dropped"
            );
            // A second p0 releases nothing more.
            plan_hints_verbs::admit(&tree, 10_000, &req("d", 0), now);
            assert_eq!(tree.session_ref_for_test(&[1]).map(|x| x.1), Some(1));
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="host-kv-tier,A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn p3_over_budget_degrades_whole_path() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            // base 500 -> budget 150: node [1] (100) fits, node [1,2] (+100) does not.
            plan_hints_verbs::admit(&tree, 500, &req("p", 3), now);
            let before = plan_hints_verbs::hint_p3_degraded_total();
            let r = plan_hints_verbs::bind_path(&tree, 500, "p", &[1, 2], now);
            assert_eq!(r.applied, plan_hints_verbs::HintApplied::Degraded);
            assert_eq!((r.tier_requested, r.tier_applied), (3, 2));
            assert_eq!(
                tree.hint_refs_for_test(&[1, 2]),
                vec![(1, 0, false), (1, 0, false)],
                "no p3 ref left, every node p2"
            );
            assert_eq!(tree.pinned_bytes_for_test(), 0);
            assert_eq!(plan_hints::lookup("p").map(|x| x.0), Some(2));
            assert_eq!(plan_hints_verbs::hint_p3_degraded_total(), before + 1);
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="host-kv-tier,A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn p3_not_pinnable_degrades_whole_plan() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = Arc::new(RadixTree::new());
            install_hooks(&tree);
            tree.insert(&[1u32], make_entry(1, vec![1], 100));
            // Middle node is on disk with no pin record: not pinnable.
            let mut mid = make_entry(2, vec![2], 200);
            mid.meta.tier = Tier::OnDisk;
            tree.insert(&[1u32, 2], mid);
            tree.insert(&[1u32, 2, 3], make_entry(3, vec![3], 300));
            let now = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("np", 3), now);
            let before = plan_hints_verbs::hint_p3_degraded_total();
            let r = plan_hints_verbs::bind_path(&tree, 10_000, "np", &[1, 2, 3], now);
            assert_eq!(r.applied, plan_hints_verbs::HintApplied::Degraded);
            assert_eq!((r.tier_requested, r.tier_applied), (3, 2));
            assert_eq!(
                tree.hint_refs_for_test(&[1, 2, 3]),
                vec![(1, 0, false), (1, 0, false), (1, 0, false)],
                "no p3 ref left, every node p2"
            );
            assert_eq!(tree.pinned_bytes_for_test(), 0);
            assert_eq!(plan_hints::lookup("np").map(|x| x.0), Some(2));
            assert_eq!(plan_hints_verbs::hint_p3_degraded_total(), before + 1);
            reset();
        }

        /// Evicts the leaf [1,2] of `two_node_tree` through the public eviction
        /// API and re-inserts a fresh [1,2] entry (the tokens survive, the entry
        /// does not).
        fn evict_and_reinsert_leaf(tree: &Arc<RadixTree>) {
            evict_leaf_for_real(tree);
            tree.insert(&[1u32, 2], make_entry(2, vec![1, 2], 200));
        }

        /// `install_hooks` installs a spill hook, under which eviction demotes
        /// the leaf to disk (entry survives). Drop the hook so the entry is removed.
        fn evict_leaf_for_real(tree: &Arc<RadixTree>) {
            tree.set_kv_spill_hook(None);
            assert!(tree.evict_one_lru(laiath_cache::radix::ResourceKind::AnyEvictable));
            assert!(tree.session_ref_for_test(&[1, 2]).is_none());
        }

        fn sref(tree: &RadixTree, path: &[u32]) -> u32 {
            tree.session_ref_for_test(path).map_or(0, |x| x.1)
        }

        fn p2ref(tree: &RadixTree, path: &[u32]) -> u32 {
            tree.hint_refs_for_test(path).last().map_or(0, |x| x.0)
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn p0_after_leaf_evicted_no_theft() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("A", 2), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "A", &[1, 2], now);
            evict_and_reinsert_leaf(&tree);
            plan_hints_verbs::admit(&tree, 10_000, &req("B", 2), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "B", &[1, 2], now);
            assert_eq!(sref(&tree, &[1]), 2);

            plan_hints_verbs::admit(&tree, 10_000, &req("A", 0), now);
            assert_eq!((p2ref(&tree, &[1, 2]), sref(&tree, &[1, 2])), (1, 1), "B's ref kept");
            assert_eq!((p2ref(&tree, &[1]), sref(&tree, &[1])), (1, 1), "B only");
            plan_hints_verbs::admit(&tree, 10_000, &req("B", 0), now);
            assert_eq!(sref(&tree, &[1, 2]) + sref(&tree, &[1]), 0);
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn bind_stale_path_reacquires() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("A", 2), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "A", &[1, 2], now);
            evict_and_reinsert_leaf(&tree);
            plan_hints_verbs::bind_path(&tree, 10_000, "A", &[1, 2], now);
            assert_eq!((p2ref(&tree, &[1, 2]), sref(&tree, &[1, 2])), (1, 1));
            assert_eq!((p2ref(&tree, &[1]), sref(&tree, &[1])), (1, 1), "old hold released");
            assert_eq!(plan_hints::lookup("A").map(|x| x.1.len()), Some(1));

            plan_hints_verbs::admit(&tree, 10_000, &req("A", 0), now);
            assert_eq!(sref(&tree, &[1, 2]) + sref(&tree, &[1]), 0);
            assert_eq!(p2ref(&tree, &[1, 2]) + p2ref(&tree, &[1]), 0);
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn retier_drops_evicted_path() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("A", 2), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "A", &[1, 2], now);
            evict_leaf_for_real(&tree);
            plan_hints_verbs::admit(&tree, 10_000, &req("A", 1), now);
            assert_eq!((p2ref(&tree, &[1]), sref(&tree, &[1])), (0, 0));
            assert!(plan_hints::lookup("A").unwrap().1.is_empty(), "evicted path dropped");
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn plan_hint_verb_unknown_after_expiry() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let t0 = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("x", 2), t0);
            plan_hints_verbs::bind_path(&tree, 10_000, "x", &[1, 2], t0);
            assert_eq!(tree.session_ref_for_test(&[1, 2]).map(|x| x.1), Some(1));
            let late = t0 + plan_hints::PLAN_IDLE_TTL + std::time::Duration::from_secs(1);
            let c: RCacheControl = NonExhaustive::new(RCacheControlVariant::PlanHint {
                plan_id: RString::from("x"),
                tier: 3,
                scope: 1,
            });
            let out = cache_control_dispatch(Some(&tree), 10_000, &c, late).unwrap();
            let v: serde_json::Value = serde_json::from_str(out.payload_json.as_str()).unwrap();
            assert_eq!(v["applied"], "pending");
            assert_eq!(v["tier_applied"], HINT_TIER_NONE);
            assert!(plan_hints::lookup("x").is_none(), "no entry recreated");
            // The drain released the p2 refs: the unheld leaf is freed, then its
            // now-childless parent (release is leaf first), so both are gone.
            assert_eq!(tree.session_ref_for_test(&[1, 2]), None);
            assert_eq!(tree.session_ref_for_test(&[1]), None);
            assert_eq!(tree.pinned_bytes_for_test(), 0);
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="host-kv-tier,A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn retier_p3_path_end_not_resident_degrades() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = Arc::new(RadixTree::new());
            install_hooks(&tree);
            tree.insert(&[1u32], make_entry(1, vec![1], 100));
            // Path end is on disk with no pin record: p2 binds, p3 cannot pin.
            let mut end = make_entry(2, vec![1, 2], 200);
            end.meta.tier = Tier::OnDisk;
            tree.insert(&[1u32, 2], end);
            let now = Instant::now();
            plan_hints_verbs::admit(&tree, 10_000, &req("b", 3), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "b", &[1], now);
            plan_hints_verbs::admit(&tree, 10_000, &req("a", 2), now);
            plan_hints_verbs::bind_path(&tree, 10_000, "a", &[1, 2], now);
            assert_eq!(
                tree.hint_refs_for_test(&[1, 2]),
                vec![(1, 1, true), (1, 0, false)]
            );
            let r = plan_hints_verbs::admit(&tree, 10_000, &req("a", 3), now);
            assert_eq!(r.applied, plan_hints_verbs::HintApplied::Degraded);
            assert_eq!(r.tier_applied, 2);
            assert_eq!(
                tree.hint_refs_for_test(&[1, 2]),
                vec![(1, 1, true), (1, 0, false)],
                "a keeps its p2 ref on both nodes"
            );
            plan_hints_verbs::admit(&tree, 10_000, &req("a", 0), now);
            assert_eq!(
                tree.hint_refs_for_test(&[1]),
                vec![(0, 1, true)],
                "b's p3 on [1] survives a's release"
            );
            assert_eq!(tree.session_ref_for_test(&[1]).map(|x| x.1), Some(1));
            // The unheld on-disk leaf [1,2] is freed by a's release (None) or zero.
            assert!(matches!(
                tree.session_ref_for_test(&[1, 2]).map(|x| x.1),
                None | Some(0)
            ));
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="host-kv-tier,A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn p3_degrade_reupgrade_down_conserves_pins() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let path = [1u32, 2];
            let now = Instant::now();
            // Budget 150: the second node does not fit -> degraded to p2.
            plan_hints_verbs::admit(&tree, 500, &req("q", 3), now);
            let r = plan_hints_verbs::bind_path(&tree, 500, "q", &path, now);
            assert_eq!(r.tier_applied, 2);
            let pre_p3 = tree.pinned_bytes_for_test();
            assert_eq!(pre_p3, 0);
            // Budget freed: re-p3 pins every node.
            tree.set_pin_budget_bytes(10_000);
            let r = plan_hints_verbs::admit(&tree, 500, &req("q", 3), now);
            assert_eq!((r.tier_requested, r.tier_applied), (3, 3));
            assert_eq!(
                tree.hint_refs_for_test(&path),
                vec![(0, 1, true), (0, 1, true)]
            );
            assert_eq!(tree.pinned_bytes_for_test(), 200);
            // p3 -> p2: pins released, p2 ref back on every node.
            let r = plan_hints_verbs::admit(&tree, 500, &req("q", 2), now);
            assert_eq!(r.tier_applied, 2);
            assert_eq!(tree.pinned_bytes_for_test(), pre_p3);
            assert_eq!(
                tree.hint_refs_for_test(&path),
                vec![(1, 0, false), (1, 0, false)]
            );
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn concurrent_bind_retier_release_counters_zero() {
            let _g = cache_session::tests::drain_guard();
            reset();
            const N: u32 = 1000;
            let tree = Arc::new(RadixTree::new());
            install_hooks(&tree);
            for i in 0..N {
                tree.insert(&[10 + i], make_entry(1, vec![i as _], 100));
            }
            let now = Instant::now();
            let base = 100_000_000;
            plan_hints_verbs::admit(&tree, base, &req("c", 2), now);
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let t = tree.clone();
            let binder = std::thread::spawn(move || {
                for i in 0..N {
                    plan_hints_verbs::bind_path(&t, base, "c", &[10 + i], Instant::now());
                }
            });
            let t = tree.clone();
            let retier = std::thread::spawn(move || {
                for i in 0..N {
                    let tier = if i % 2 == 0 { 3 } else { 2 };
                    plan_hints_verbs::admit(&t, base, &req("c", tier), Instant::now());
                }
            });
            std::thread::spawn(move || {
                assert!(binder.join().is_ok(), "joined thread panicked");
                assert!(retier.join().is_ok(), "joined thread panicked");
                done_tx.send(()).ok();
            });
            done_rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("concurrent plan-hint mutations finished under the watchdog");
            plan_hints_verbs::admit(&tree, base, &req("c", 0), Instant::now());
            for i in 0..N {
                let p = [10 + i];
                assert!(
                    tree.session_ref_for_test(&p).is_none_or(|x| x.1 == 0),
                    "session_ref leaked on {p:?}"
                );
                assert!(
                    tree.hint_refs_for_test(&p)
                        .iter()
                        .all(|&(p2, p3, pinned)| p2 == 0 && p3 == 0 && !pinned),
                    "tier ref leaked on {p:?}"
                );
            }
            assert_eq!(tree.pinned_bytes_for_test(), 0);
            assert!(plan_hints::lookup("c").is_none());
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn plan_hint_verb_rows() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            let keys = [
                "applied",
                "degraded_total",
                "pin_budget_bytes",
                "pinned_bytes",
                "tier_applied",
                "tier_requested",
                "verb",
            ];
            let check_keys = |v: &serde_json::Value| {
                let mut got: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
                got.sort_unstable();
                assert_eq!(got, keys);
            };

            // unknown plan: no registry entry is created.
            let v = dispatch_hint(&tree, 100, "zz", 3);
            check_keys(&v);
            assert_eq!(v["verb"], "plan_hint");
            assert_eq!(v["applied"], "pending");
            assert_eq!(v["tier_applied"], HINT_TIER_NONE);
            assert!(plan_hints::lookup("zz").is_none());

            // known plan, degraded p3 (budget 30% of 100 = 30 < 100).
            plan_hints_verbs::admit(&tree, 100, &req("v", 1), now);
            plan_hints_verbs::bind_path(&tree, 100, "v", &[1], now);
            let before = plan_hints_verbs::hint_p3_degraded_total();
            let v = dispatch_hint(&tree, 100, "v", 3);
            check_keys(&v);
            assert_eq!(v["applied"], "degraded");
            assert_eq!(v["tier_requested"], 3);
            assert_eq!(v["tier_applied"], 2);
            assert_eq!(v["pin_budget_bytes"], 30);
            assert_eq!(v["degraded_total"], before + 1);

            // ok: p0 releases and removes the plan.
            let v = dispatch_hint(&tree, 100, "v", 0);
            check_keys(&v);
            assert_eq!(v["applied"], "ok");
            assert_eq!(v["tier_applied"], 0);
            assert!(plan_hints::lookup("v").is_none());
            reset();
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn plan_hint_verb_p0_releases_tokenize_entry() {
            if !crate::tokenize_reuse::test_global_enabled() {
                eprintln!("SKIP: tokenize reuse disabled");
                return;
            }
            crate::tokenize_reuse::test_global_insert("fix15-s-evict", "fix15-p-evict");
            crate::tokenize_reuse::test_global_insert("fix15-s-keep", "fix15-p-keep");
            let hint = |tier: u8| -> serde_json::Value {
                let c: RCacheControl = NonExhaustive::new(RCacheControlVariant::PlanHint {
                    plan_id: RString::from("fix15-p-evict"),
                    tier,
                    scope: 1,
                });
                let out = cache_control_dispatch(None, 0, &c, Instant::now()).unwrap();
                serde_json::from_str(out.payload_json.as_str()).unwrap()
            };
            // Tier 2 leaves the entry; tier 0 drops it (no radix tree).
            assert_eq!(hint(2)["applied"], "no_radix");
            assert!(crate::tokenize_reuse::test_global_has("fix15-s-evict"));
            let v = hint(0);
            assert_eq!(v["applied"], "no_radix");
            assert!(!crate::tokenize_reuse::test_global_has("fix15-s-evict"));
            assert!(crate::tokenize_reuse::test_global_has("fix15-s-keep"));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn amend_before_registration_wins_over_request_hint() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            // request declared tier 1 at engine entry
            plan_hints::pending_write(&req("p", 1));
            // amend 3 arrives before handle_open: plan unknown -> pending
            let r = plan_hints_verbs::admit_existing(&tree, 10_000, &req("p", 3), now);
            assert_eq!(r.applied, plan_hints_verbs::HintApplied::Pending);
            assert!(plan_hints::lookup("p").is_none(), "no registry entry from an amend");
            // handle_open admits the request's own tier 1 but takes the amend
            let (r, eff) = plan_hints_verbs::admit_with_pending(&tree, 10_000, &req("p", 1), now);
            assert_eq!(eff.tier, 3);
            assert_eq!(r.tier_applied, 3);
            assert_eq!(plan_hints::lookup("p").map(|x| x.0), Some(3));
            // entry consumed; a later amend takes the normal Retier path
            let r = plan_hints_verbs::admit_existing(&tree, 10_000, &req("p", 1), now);
            assert_eq!(r.applied, plan_hints_verbs::HintApplied::Ok);
            assert_eq!(plan_hints::lookup("p").map(|x| x.0), Some(1));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn request_after_amend_wins_and_registered_amend_updates_pending() {
            let _g = cache_session::tests::drain_guard();
            reset();
            let tree = two_node_tree();
            let now = Instant::now();
            // amend 3 first, then the request declares 1 (arrived later): 1 wins
            plan_hints_verbs::admit_existing(&tree, 10_000, &req("a", 3), now);
            plan_hints::pending_write(&req("a", 1));
            let (_, eff) = plan_hints_verbs::admit_with_pending(&tree, 10_000, &req("a", 1), now);
            assert_eq!(eff.tier, 1);
            // plan registered, a second request of it is queued (declared 1),
            // then an amend 3 arrives: it must beat the queued declare
            plan_hints::pending_write(&req("a", 1));
            plan_hints_verbs::admit_existing(&tree, 10_000, &req("a", 2), now);
            let (_, eff) = plan_hints_verbs::admit_with_pending(&tree, 10_000, &req("a", 1), now);
            assert_eq!(eff.tier, 2);
            assert_eq!(plan_hints::lookup("a").map(|x| x.0), Some(2));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn pending_undo_and_cap_evicts_oldest() {
            let _g = cache_session::tests::drain_guard();
            reset();
            // undo removes only the caller's own write
            let tok = plan_hints::pending_write(&req("u", 1));
            plan_hints::pending_undo("u", tok);
            assert!(plan_hints::pending_take("u").is_none());
            let old = plan_hints::pending_write(&req("u", 1));
            plan_hints::pending_write(&req("u", 3));
            plan_hints::pending_undo("u", old);
            assert_eq!(plan_hints::pending_take("u"), Some((3, 1)));
            // a full table evicts its oldest entry, never the new write
            for i in 0..plan_hints::MAX_PENDING {
                plan_hints::pending_write(&req(&format!("c{i}"), 1));
            }
            plan_hints::pending_write(&req("over", 2));
            assert!(plan_hints::pending_take("c0").is_none(), "oldest evicted");
            assert_eq!(plan_hints::pending_take("c1"), Some((1, 1)));
            assert_eq!(plan_hints::pending_take("over"), Some((2, 1)));
            // overwriting an existing plan in a full table evicts nothing
            for i in 0..plan_hints::MAX_PENDING {
                plan_hints::pending_write(&req(&format!("d{i}"), 1));
            }
            plan_hints::pending_write(&req("d5", 3));
            assert_eq!(plan_hints::pending_take("d0"), Some((1, 1)));
            assert_eq!(plan_hints::pending_take("d5"), Some((3, 1)));
            // take/undo churn must not grow the order queue without bound
            for i in 0..(4 * plan_hints::MAX_PENDING) {
                let id = format!("x{i}");
                plan_hints::pending_write(&req(&id, 1));
                plan_hints::pending_take(&id);
            }
            reset();
        }
    }

    // -----------------------------------------------------------------
    // `cache_control_dispatch` (Wave C / C5, ABI v0.22)
    // -----------------------------------------------------------------

    mod cache_control_dispatch_tests {
        use super::*;
        use abi_stable::nonexhaustive_enum::NonExhaustive;
        use abi_stable::std_types::ROption as RO;

        fn open(priority: u32, pin_ttl_ms: Option<u64>) -> RCacheControl {
            NonExhaustive::new(RCacheControlVariant::OpenCacheSession {
                priority,
                pin_ttl_ms: pin_ttl_ms.map(RO::RSome).unwrap_or(RO::RNone),
            })
        }

        fn set_priority(handle: u64, priority: u32) -> RCacheControl {
            NonExhaustive::new(RCacheControlVariant::SetSessionPriority { handle, priority })
        }

        fn pin(handle: u64, ttl_ms: Option<u64>) -> RCacheControl {
            NonExhaustive::new(RCacheControlVariant::PinSession {
                handle,
                ttl_ms: ttl_ms.map(RO::RSome).unwrap_or(RO::RNone),
                device_only: false,
            })
        }

        fn demote(handle: u64) -> RCacheControl {
            NonExhaustive::new(RCacheControlVariant::DemoteSession { handle })
        }

        fn release(handle: u64) -> RCacheControl {
            NonExhaustive::new(RCacheControlVariant::ReleaseSession { handle })
        }

        fn payload(outcome: &RCacheControlOutcome) -> serde_json::Value {
            serde_json::from_str(outcome.payload_json.as_str()).expect("valid JSON payload")
        }

        /// RAII: force the process-global demote-worker "started" latch to
        /// already-consumed for the duration of a test, so `cache_control_dispatch`'s
        /// internal `ensure_demote_worker` calls on a verb's happy path become
        /// no-ops instead of spawning a REAL background thread. That thread
        /// would otherwise permanently bind itself to THIS test's throwaway
        /// tree (the "SINGLE-TREE ASSUMPTION" documented on
        /// `ensure_demote_worker`) and keep draining the shared
        /// process-global demote queue for the rest of the test binary's
        /// life -- racing with `demote_is_queued_when_the_worker_is_ready`'s
        /// own manual `run_demote_queue_once` call, which assumes nothing
        /// else is consuming that queue. Restores the previous value on drop.
        struct SilenceRealDemoteWorker(bool);
        impl SilenceRealDemoteWorker {
            fn new() -> Self {
                let prev = demote_worker_started_for_test();
                set_demote_worker_started_for_test(true);
                Self(prev)
            }
        }
        impl Drop for SilenceRealDemoteWorker {
            fn drop(&mut self) {
                set_demote_worker_started_for_test(self.0);
            }
        }

        // -- e2e chain --
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="host-kv-tier,A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn full_verb_chain_open_attach_priority_pin_demote_release() {
            let _guard = cache_session::tests::drain_guard();
            let _no_worker = SilenceRealDemoteWorker::new();
            let tree = Arc::new(RadixTree::new());
            install_hooks(&tree);
            tree.set_pin_budget_bytes(1_000_000);
            let path = vec![201u32, 202];
            tree.insert(&path, make_entry(2, vec![50], 100));
            let now = Instant::now();

            // OpenCacheSession.
            let out = cache_control_dispatch(Some(&tree), 1_000_000, &open(0, None), now)
                .expect("open must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "open_cache_session");
            assert_eq!(p["outcome"], "opened");
            let handle = out.handle;
            assert_ne!(handle, 0);

            // Attach the path outside the dispatch surface (attach_path has
            // no `RCacheControl` verb of its own -- it is wired from the
            // driver's terminal radix inserts, per `state.rs`).
            assert_eq!(
                attach_path(&tree, CacheSessionHandle(handle), &path, now),
                AttachOutcome::Attached
            );

            // SetSessionPriority.
            let out = cache_control_dispatch(
                Some(&tree),
                1_000_000,
                &set_priority(handle, PrefixMeta::PRIO_HIGH),
                now,
            )
            .expect("set_session_priority must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "set_session_priority");
            assert_eq!(p["outcome"], "ok");
            assert_eq!(p["reasserted"], 1);

            // PinSession.
            let out = cache_control_dispatch(
                Some(&tree),
                1_000_000,
                &pin(handle, Some(60_000)),
                now,
            )
            .expect("pin_session must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "pin_session");
            assert_eq!(p["outcome"], "pinned");
            assert_eq!(p["pinned"], 1);

            // DemoteSession: the path is still pinned from the previous
            // step, and `demote_session` (unlike `drain_pending_cleanup`)
            // does NOT unpin first -- a pinned node refuses the demote
            // (`DemoteOutcome::Pinned`), per its own documented contract.
            let out = cache_control_dispatch(Some(&tree), 1_000_000, &demote(handle), now)
                .expect("demote_session must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "demote_session");
            assert_eq!(p["outcome"], "ok");
            assert_eq!(p["pinned_refused"], 1);
            assert_eq!(p["demoted"], 0);

            // ReleaseSession: the drain's `ReleasedLast` branch DOES unpin
            // before demoting, so the actual demote happens here.
            let out = cache_control_dispatch(Some(&tree), 1_000_000, &release(handle), now)
                .expect("release_session must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "release_session");
            // `release_session`'s own sequence is `close_session` (marks,
            // since the entry still holds `token_paths` at that instant)
            // THEN `drain_pending_cleanup` (which finalizes it) -- so the
            // recorded `closed` outcome is `MarkedPendingCleanup`, not
            // `Removed`, even though the very same call's drain pass goes
            // on to finalize (remove) it. Mirrors
            // `release_session_nets_ref_back_to_zero`'s own assertion.
            assert_eq!(p["outcome"], "marked_pending_cleanup");
            assert_eq!(p["drain"]["paths"], 1);
            assert_eq!(p["drain"]["demoted"], 1);
            // G-NEW-N(c) reachability guard (audit finding, 2026-09-16): the
            // background-demote cumulative totals were pub fns unreachable
            // from outside the crate, and the fix surfacing them into this
            // exact JSON payload had no test coverage of its own -- silently
            // reversible. Assert both keys are present (not just that the
            // report doesn't error), so a future refactor that drops them
            // from `drain_report_json` fails a test instead of just fading
            // out of the ABI surface unnoticed.
            assert!(
                p["drain"]["background_demote_demoted_total"].is_u64(),
                "release_session's drain payload must carry the cumulative \
                 background-demote counters (G-NEW-N(c)): {p}"
            );
            assert!(
                p["drain"]["background_demote_refused_total"].is_u64(),
                "release_session's drain payload must carry the cumulative \
                 background-demote-refusal counter (G-NEW-N(c)): {p}"
            );
        }

        // -- rt = None behavior --
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn no_radix_open_and_release_still_manage_the_registry() {
            let _guard = cache_session::tests::drain_guard();
            let now = Instant::now();

            let out = cache_control_dispatch(None, 0, &open(0, None), now)
                .expect("open must not error even with no radix tree");
            let p = payload(&out);
            assert_eq!(p["verb"], "open_cache_session");
            assert_eq!(p["outcome"], "opened");
            let handle = out.handle;
            assert_ne!(handle, 0);

            let out = cache_control_dispatch(None, 0, &release(handle), now)
                .expect("release must not error with no radix tree");
            let p = payload(&out);
            assert_eq!(p["verb"], "release_session");
            assert_eq!(p["outcome"], "closed_no_radix");
            assert_eq!(p["closed"], "removed");

            // Second release of the same (now-gone) handle reports not-found
            // bookkeeping, not a crash.
            let out = cache_control_dispatch(None, 0, &release(handle), now)
                .expect("re-release must not error");
            let p = payload(&out);
            assert_eq!(p["closed"], "not_found");
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn no_radix_priority_pin_demote_report_no_radix() {
            let _guard = cache_session::tests::drain_guard();
            let now = Instant::now();
            let out = cache_control_dispatch(None, 0, &open(0, None), now).unwrap();
            let handle = out.handle;

            let out = cache_control_dispatch(None, 0, &set_priority(handle, 5), now).unwrap();
            assert_eq!(payload(&out)["outcome"], "no_radix");

            let out = cache_control_dispatch(None, 0, &pin(handle, Some(1_000)), now).unwrap();
            assert_eq!(payload(&out)["outcome"], "no_radix");

            let out = cache_control_dispatch(None, 0, &demote(handle), now).unwrap();
            assert_eq!(payload(&out)["outcome"], "no_radix");
        }

        // -- unknown handle --
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn unknown_handle_reports_not_found_never_panics() {
            let _guard = cache_session::tests::drain_guard();
            let tree = Arc::new(RadixTree::new());
            let now = Instant::now();
            let bogus = u64::MAX;

            let out =
                cache_control_dispatch(Some(&tree), 1_000_000, &set_priority(bogus, 5), now)
                    .unwrap();
            assert_eq!(payload(&out)["outcome"], "not_found");

            let out = cache_control_dispatch(Some(&tree), 1_000_000, &pin(bogus, Some(1_000)), now)
                .unwrap();
            assert_eq!(payload(&out)["outcome"], "not_found");

            let out = cache_control_dispatch(Some(&tree), 1_000_000, &demote(bogus), now).unwrap();
            assert_eq!(payload(&out)["outcome"], "not_found");

            let out = cache_control_dispatch(Some(&tree), 1_000_000, &release(bogus), now).unwrap();
            assert_eq!(payload(&out)["outcome"], "not_found");
        }

        // -- saturated registry --
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn saturated_registry_open_reports_registry_saturated() {
            let _guard = cache_session::tests::drain_guard();
            let now = Instant::now();
            // Fill the registry with sessions holding token_paths (so none
            // of them is droppable by `evict_lru_if_full`'s pass 1) until it
            // is genuinely saturated (`MAX_CACHE_SESSIONS` is private to
            // `cache_session`, so this drives the real cap by observing
            // `open_session` itself return `None` rather than duplicating
            // its value here), then confirm the next `OpenCacheSession`
            // dispatch reports `registry_saturated` rather than panicking
            // or silently returning handle 0 with a misleading "opened".
            let mut handles = Vec::new();
            while let Some(h) = cache_session::open_session(0, None, now) {
                assert!(cache_session::set_token_paths_for_test(h, vec![vec![9u32]]));
                handles.push(h);
            }

            let out = cache_control_dispatch(None, 0, &open(0, None), now)
                .expect("saturated open must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "open_cache_session");
            assert_eq!(p["outcome"], "registry_saturated");
            assert_eq!(out.handle, 0);

            // Clean up so this test doesn't leak thousands of undrainable
            // sessions into the shared process-global registry for later
            // test runs.
            for h in handles {
                cache_session::set_token_paths_for_test(h, Vec::new());
                cache_session::close_session(h, now);
            }
        }

        // -- unknown verb (NonExhaustive discriminant poisoning) --
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn unrecognized_discriminant_returns_unknown_verb_never_panics() {
            let _guard = cache_session::tests::drain_guard();
            // ManuallyDrop: since ABI v0.28 `PlanHint` owns an `RString`, so the
            // drop glue of a poisoned (unknown) tag would free garbage.
            let mut req = std::mem::ManuallyDrop::new(open(0, None));
            // Poison the discriminant byte the same way
            // `nonexhaustive_unknown_variant.rs` does in the ABI crate's own
            // test suite -- simulates a NEWER api.exe sending a verb this
            // engine build doesn't recognize.
            unsafe {
                let p = &mut *req as *mut RCacheControl as *mut u8;
                *p = 200;
            }
            let now = Instant::now();
            let out = cache_control_dispatch(None, 0, &req, now)
                .expect("unknown discriminant must not error");
            let p = payload(&out);
            assert_eq!(p["verb"], "unknown");
            assert_eq!(p["outcome"], "unknown_verb");
            assert_eq!(out.handle, 0);
        }
    }

    /// D9-style layering gate: `cache_session_verbs.rs` may reference
    /// `laiath_cache` (that's the deliberate seam), but must never name a
    /// cache-internal *resource identity* type (`BlockId`/`GdnSlotId`/
    /// `DiskId`) in its non-test code -- those names may only appear inside
    /// an item directly gated by `#[cfg(test)]` (a single test-only helper
    /// fn, or the trailing `mod tests { ... }` block), where the test
    /// harness legitimately installs spill/release hooks using them.
    ///
    /// A31-hardening (2026-09-16): this used to truncate the scan at the
    /// FIRST `#[cfg(test)]` occurrence in the whole file and treat
    /// everything after it as test code -- but this file has several small
    /// `#[cfg(test)] pub(crate) fn ..._for_test()` helpers scattered well
    /// before the real `mod tests` block (e.g. `clear_demote_queue_for_test`
    /// at the top of the file), so that truncation silently excluded ALL
    /// production code after the first such helper -- including C5's entire
    /// `cache_control_dispatch` (~280 lines) -- from the gate. Rewritten to
    /// track `#[cfg(test)]` as a per-item attribute: it skips only the ONE
    /// item immediately following each `#[cfg(test)]` line (via brace-depth
    /// balancing, so a single-line fn item and a multi-line `mod tests { .. }`
    /// block are both handled), and resumes scanning production code
    /// immediately after that item ends.
    ///
    /// The needles are assembled with `concat!` so this test's own source
    /// lines cannot match themselves.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn d9_layering_gate() {
        let src = include_str!("cache_session_verbs.rs");
        let needles = [
            concat!("Block", "Id"),
            concat!("Gdn", "SlotId"),
            concat!("Disk", "Id"),
        ];
        let mut skip_until_depth_zero: Option<i32> = None;
        let mut pending_test_gate = false;
        for (lineno, line) in src.lines().enumerate() {
            let trimmed = line.trim_start();

            if let Some(_target_depth) = skip_until_depth_zero {
                let depth_delta = brace_delta(line);
                let new_depth = skip_until_depth_zero.unwrap() + depth_delta;
                if new_depth <= 0 && line.contains(['{', '}', ';']) {
                    skip_until_depth_zero = None;
                } else {
                    skip_until_depth_zero = Some(new_depth);
                }
                continue;
            }

            if trimmed == "#[cfg(test)]" {
                pending_test_gate = true;
                continue;
            }
            if pending_test_gate {
                pending_test_gate = false;
                // The gated item starts on this line. If it opens a brace
                // block, skip lines until that block's depth returns to 0;
                // if it's a single-line item (ends in `;`, e.g. a `use` or
                // a one-line const), nothing further to skip.
                let delta = brace_delta(line);
                if delta > 0 {
                    skip_until_depth_zero = Some(delta);
                }
                continue;
            }

            if trimmed.starts_with("//") {
                continue;
            }
            for needle in needles {
                assert!(
                    !line.contains(needle),
                    "D9 violation: cache_session_verbs.rs:{} names `{}` in non-test code: {}",
                    lineno + 1,
                    needle,
                    line.trim()
                );
            }
        }
    }

    /// Net `{`/`}` delta for one line, used by [`d9_layering_gate`] to
    /// balance brace depth while skipping a `#[cfg(test)]`-gated item.
    fn brace_delta(line: &str) -> i32 {
        line.chars().fold(0i32, |acc, c| match c {
            '{' => acc + 1,
            '}' => acc - 1,
            _ => acc,
        })
    }
}

#[cfg(test)]
mod cov_tests {
    // ---------------------------------------------------------------------
    // Coverage tests (qwen-path ULT coverage, WP12b2): poison arms of the
    // demote queue and the stale-record drop of `bind_path`.
    // ---------------------------------------------------------------------
    use super::*;
    use crate::plan_hints::{self, HintRequest};
    use laiath_cache::memory::BlockId;
    use laiath_cache::radix::{PrefixEntry, PrefixMeta};
    use std::collections::HashSet;

    fn make_entry(token_len: usize, blocks: Vec<BlockId>, kv_bytes: usize) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes,
                ..Default::default()
            },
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

    fn install_hooks(tree: &RadixTree) {
        tree.set_block_release_hook(Some(Box::new(move |_ids: &HashSet<BlockId>, _mtp| {})));
        tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
        tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));
        let next_id = Arc::new(Mutex::new(0u64));
        tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            let mut n = next_id.lock().unwrap_or_else(|e| e.into_inner());
            let id = *n;
            *n += 1;
            Some(laiath_cache::radix::DiskId(id))
        })));
    }

    /// Restores the shared demote-queue state even when an assert fails.
    struct QueueReset;
    impl Drop for QueueReset {
        fn drop(&mut self) {
            demote_queue().0.clear_poison();
            set_demote_worker_ready_for_test(false);
            clear_demote_queue_for_test();
        }
    }

    fn poison_demote_queue() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = demote_queue().0.lock().unwrap_or_else(|e| e.into_inner());
            panic!("cov_tests: poison the demote queue");
        }));
        assert!(r.is_err());
        assert!(demote_queue().0.is_poisoned());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn try_queue_demote_recovers_from_poisoned_queue() {
        let _g = cache_session::tests::drain_guard();
        clear_demote_queue_for_test();
        let _reset = QueueReset;
        set_demote_worker_ready_for_test(true);
        poison_demote_queue();

        assert!(try_queue_demote(&[1, 2]));
        let q = demote_queue().0.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(q.len(), 1);
        assert_eq!(q.front().map(|p| p.as_slice()), Some(&[1u32, 2][..]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn run_demote_queue_once_recovers_from_poisoned_queue_and_counts_refusal() {
        let _g = cache_session::tests::drain_guard();
        clear_demote_queue_for_test();
        let _reset = QueueReset;
        reset_background_demote_totals_for_test();
        demote_queue()
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(vec![7, 8, 9]);
        poison_demote_queue();

        let tree = RadixTree::new();
        assert_eq!(run_demote_queue_once(&tree), (0, 1));
        assert_eq!(background_demote_refused_total(), 1);
        assert_eq!(background_demote_demoted_total(), 0);
        assert!(demote_queue()
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bind_path_stale_record_for_missing_end_is_dropped() {
        let _g = cache_session::tests::drain_guard();
        plan_hints::reset_for_test();
        reset_pin_budget_latch_for_test();
        let tree = Arc::new(RadixTree::new());
        install_hooks(&tree);
        tree.insert(&[1u32], make_entry(1, vec![1], 100));
        tree.insert(&[1u32, 2], make_entry(2, vec![1, 2], 200));
        let now = Instant::now();
        let req = HintRequest {
            plan_id: "A".to_string(),
            tier: 2,
            scope: 1,
        };
        plan_hints_verbs::admit(&tree, 10_000, &req, now);
        plan_hints_verbs::bind_path(&tree, 10_000, "A", &[1, 2], now);
        assert_eq!(plan_hints::lookup("A").map(|l| l.1.len()), Some(1));

        // Evict the leaf for real (no spill hook, so the entry is removed);
        // the plan keeps its now-stale record of [1,2].
        tree.set_kv_spill_hook(None);
        assert!(tree.evict_one_lru(laiath_cache::radix::ResourceKind::AnyEvictable));
        assert!(tree.session_ref_for_test(&[1, 2]).is_none());

        let report = plan_hints_verbs::bind_path(&tree, 10_000, "A", &[1, 2], now);
        assert_eq!(report.applied, plan_hints_verbs::HintApplied::NoBind);
        let (_, bound) = plan_hints::lookup("A").expect("plan A still registered");
        assert!(bound.iter().all(|b| b.tokens.as_slice() != [1u32, 2]));

        plan_hints::reset_for_test();
        reset_pin_budget_latch_for_test();
    }
}
