// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Cache session registry — Wave C commit C1 (registry + handle plumbing
//! only, see `docs/architecture/session-aware-cache-lifecycle.md`).
//!
//! This module owns the **opaque handle → token-path(s)** mapping described
//! in the design doc's D8 (`SessionRegistry` lives in `laiath-engine`, not
//! `laiath-cache`). It is the future capability object that later commits
//! (C3+) will use to translate the `set_session_priority` /
//! `pin_session` / `release_session` / `demote_session` verbs into
//! `laiath-cache` calls.
//!
//! **This commit is registry plumbing only.** No verb logic, no
//! `laiath-cache` calls of any kind live here yet.
//!
//! ## D9 hard layering gate (§7 non-goal)
//!
//! Per the design doc's D9 acceptance gate (§2.3/§2.4): a cache session's
//! `SessionEntry` maps a handle to **token paths**, never to resource
//! handles. This file must never import a `laiath_cache::` type — no
//! `BlockId`, `GdnSlotId`, `DiskId`, or any other cache-internal identity may
//! appear here. `laiath-cache` must never learn what a "session" is; this
//! module must never learn what a `BlockId` is. Mechanically enforced by the
//! `d9_layering_gate` test below, which scans this file's own source text for
//! those names on non-comment lines.
//!
//! ## Lazy expiry, not a timer
//!
//! Mirroring the D2 precedent in `laiath-cache/src/radix.rs`'s
//! `expire_pins`: there is no background thread and no timer here. Expiry is
//! **eventual, not instantaneous** — an expired session sits in the map
//! until the next call to a public registry operation, which sweeps it
//! first. A session that outlives its TTL but is never touched by another
//! registry call can sit around, expired-but-present, indefinitely.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Opaque capability handle for a cache session. Deliberately a distinct
/// type from `REngineHandle` (`handle.rs`) — a cache session outlives
/// individual requests, so it must not share a handle space or lifetime
/// with the per-request handle registry.
///
/// ## Generation scheme
///
/// The handle is 64 random bits drawn from the OS CSPRNG via
/// `laiath_model::crypto::random_u64`. `0` is reserved (never issued) and a
/// draw that collides with a live session is rejected and redrawn (see
/// `open_session_in`). If the OS RNG fails, no handle is issued.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheSessionHandle(pub u64);

/// Parse a client-supplied `engine.cache_session` extras value into a
/// handle. Fail-safe by construction: any non-numeric / empty / zero /
/// out-of-range value yields `None`, which every call site treats as "no
/// session" (D8: absent or malformed records nothing). Never panics. `0`
/// is rejected because the registry never issues it (the hash-derived
/// value is remapped away from `0`; see `open_session_in`), so it can only
/// be a client mistake or a probe.
// Sole non-test caller is `handle_open`/the MTP bypass drivers in
// `#[cfg(feature = "sycl")] mod driver`, so this is dead in the non-sycl
// build only (same narrowing as `touch_session` below).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn parse_handle(s: &str) -> Option<CacheSessionHandle> {
    match s.trim().parse::<u64>() {
        Ok(0) | Err(_) => None,
        Ok(v) => Some(CacheSessionHandle(v)),
    }
}

/// Registry-entry bookkeeping for one open cache session.
///
/// `token_paths` is `Vec<Vec<u32>>` (raw token ids), not a `laiath_cache`
/// type — see the module-level D9 note. Nothing in this struct names a
/// cache resource (`BlockId`/`GdnSlotId`/`DiskId`); it is purely
/// token-path-keyed, per D8/D9.
struct SessionEntry {
    /// Non-empty only from C3 onward (the verb logic populates it); this
    /// commit already *reads* it as the droppability predicate in
    /// `drop_or_mark`, so it is not dead code.
    token_paths: Vec<Vec<u32>>,
    /// Read by `session_snapshot`/`raise_session_priority` (C3); those in
    /// turn have no non-test caller until C4 wires the request path, so a
    /// non-test build still sees this field as unread.
    #[allow(dead_code)]
    priority: u32,
    pin_ttl: Option<Duration>,
    last_touch: Instant,
    expires_at: Instant,
    /// Mark-then-drain. Set when a sweep/LRU pass wanted to remove this entry
    /// but it still holds `token_paths` -- i.e. cache-side state (pinned=2,
    /// raised priority/session_ref) that only a future commit (C3) can
    /// release via laiath-cache calls. Never removed while set; see
    /// `pending_cleanup`/`finalize_cleanup`.
    ///
    /// Note: `pending_cleanup()` (the free function) drains `token_paths` out
    /// of this entry via `std::mem::take` on snapshot -- see that function's
    /// doc comment for the resulting at-most-once-per-snapshot contract.
    pending_cleanup: bool,
}

/// Registry-entry eviction cap (bounded LRU of *registry entries*, not a
/// cache-eviction policy — this only ever frees `SessionEntry` bookkeeping,
/// never touches `laiath-cache`).
///
/// D8/OQ-3 PLACEHOLDER — TODO: tune via A/B.
const MAX_CACHE_SESSIONS: usize = 4096;

/// No TTL was requested at `open_session` — this is the sentinel expiry
/// horizon used instead. Chosen so an un-pinned, never-touched session
/// still eventually becomes sweep-eligible rather than living forever;
/// `touch_session` extends it forward by the same amount each call, so an
/// actively-used session never actually expires in practice.
///
/// D8/OQ-3 PLACEHOLDER — TODO: tune via A/B.
const DEFAULT_SESSION_TTL: Duration = Duration::from_secs(24 * 60 * 60);

/// Maximum draws per `open_session_in` before giving up (zero or
/// colliding draws are rejected and redrawn).
const MAX_HANDLE_DRAWS: usize = 8;

struct Registry {
    sessions: Mutex<HashMap<u64, SessionEntry>>,
}

impl Registry {
    fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
        }
    }
}

/// Outcome of [`drop_or_mark`] / [`close_session`]: whether an entry was
/// actually removed, merely marked for a future drain (because it still
/// holds `token_paths`), or didn't exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseOutcome {
    Removed,
    MarkedPendingCleanup,
    NotFound,
}

/// Single removal gate: the ONLY place other than `finalize_cleanup`
/// allowed to `sessions.remove(...)`. An entry is droppable iff its
/// `token_paths` is empty (no cache-side state to release); otherwise it is
/// marked `pending_cleanup` and left in place for a future commit (C3) to
/// drain via `pending_cleanup`/`finalize_cleanup`.
fn drop_or_mark(sessions: &mut HashMap<u64, SessionEntry>, handle: u64) -> CloseOutcome {
    match sessions.get_mut(&handle) {
        None => CloseOutcome::NotFound,
        Some(e) if e.token_paths.is_empty() => {
            sessions.remove(&handle);
            CloseOutcome::Removed
        }
        Some(e) => {
            e.pending_cleanup = true;
            CloseOutcome::MarkedPendingCleanup
        }
    }
}

/// D2-style lazy sweep (see module docs): considers every entry whose
/// `expires_at <= now`. No timer, no background thread — purely reactive,
/// called at the top of every public registry operation below.
///
/// Per-entry outcome goes through `drop_or_mark`: an expired entry with no
/// `token_paths` is removed; one that still holds `token_paths` is marked
/// `pending_cleanup` and left in place (see module docs on mark-then-drain).
fn sweep_expired(sessions: &mut HashMap<u64, SessionEntry>, now: Instant) {
    let expired: Vec<u64> = sessions
        .iter()
        .filter(|(_, entry)| entry.expires_at <= now)
        .map(|(&h, _)| h)
        .collect();
    for handle in expired {
        drop_or_mark(sessions, handle);
    }
}

/// Evicts registry entries to make room, if the map is at capacity.
/// Registry-entry LRU, not cache LRU. `cap` is parameterized so tests can
/// exercise the exact same logic against a small capacity instead of
/// `MAX_CACHE_SESSIONS`.
///
/// Iterates candidates in ascending `last_touch` order (oldest first). The
/// first candidate with empty `token_paths` is removed and eviction
/// succeeds. A candidate that still holds `token_paths` is instead marked
/// `pending_cleanup` (mark-then-drain) and the next-oldest candidate is
/// tried. Returns `false` if every candidate gets marked and none is
/// droppable — the registry is full of undrainable sessions and the caller
/// must not insert.
fn evict_lru_if_full(sessions: &mut HashMap<u64, SessionEntry>, cap: usize) -> bool {
    if sessions.len() < cap {
        return true;
    }
    let mut candidates: Vec<u64> = sessions.keys().copied().collect();
    candidates.sort_by_key(|h| sessions[h].last_touch);

    // Pass 1 (side-effect-free search): find the first droppable (pathless)
    // candidate and remove only that one. Marks nothing along the way — a
    // pathful candidate scanned before the droppable one must not be
    // condemned for a search that turned out not to need it (marks are
    // monotonic and only cleared by `finalize_cleanup`, so a needless mark
    // here would permanently reduce registry capacity for no reason).
    if let Some(&victim) = candidates
        .iter()
        .find(|h| sessions[h].token_paths.is_empty())
    {
        sessions.remove(&victim);
        return true;
    }

    // Pass 2: every candidate is pathful (that's why pass 1 found nothing
    // droppable), so mark them all `pending_cleanup` for a future drain.
    for handle in candidates {
        if let Some(e) = sessions.get_mut(&handle) {
            e.pending_cleanup = true;
        }
    }
    false
}

fn registry() -> &'static Registry {
    use std::sync::OnceLock;
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

/// Computes an expiry deadline, clamping rather than panicking on
/// overflow. Tries the requested TTL, falls back to `DEFAULT_SESSION_TTL`,
/// falls back to `now` itself (immediate expiry) if even that overflows. A
/// caller-controlled `Duration` must never be able to panic this function —
/// it runs inside the registry mutex, and a panic here would poison the
/// mutex for every session in the process.
fn expiry_from(now: Instant, ttl: Duration) -> Instant {
    now.checked_add(ttl).unwrap_or_else(|| {
        tracing::warn!(
            event = "cache_session_expiry_overflow",
            "requested TTL overflowed Instant arithmetic; falling back to DEFAULT_SESSION_TTL"
        );
        now.checked_add(DEFAULT_SESSION_TTL).unwrap_or(now)
    })
}

/// Opens a new cache session, returning a fresh, never-before-issued
/// handle.
///
/// `now` is threaded explicitly (rather than calling `Instant::now()`
/// internally) so registry mechanics — LRU eviction, lazy expiry — are
/// deterministically testable without sleep-based flakiness. Production
/// call sites simply pass `Instant::now()`.
///
/// Sweeps expired entries first, then evicts registry entries if at
/// `MAX_CACHE_SESSIONS` capacity, before inserting the new one. Returns
/// `None` if eviction fails to make room (the registry is saturated with
/// sessions that still hold `token_paths` and cannot yet be dropped — see
/// `evict_lru_if_full`).
///
/// `#[allow(dead_code)]`: not yet called outside tests — this commit is
/// registry plumbing only; the verb logic that will call these lands in a
/// later commit (C3).
#[allow(dead_code)]
pub fn open_session(
    priority: u32,
    pin_ttl: Option<Duration>,
    now: Instant,
) -> Option<CacheSessionHandle> {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut draw = || match laiath_model::crypto::random_u64() {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::error!(error = %e, "cache session handle: OS RNG failed");
            None
        }
    };
    open_session_in(
        &mut sessions,
        &mut draw,
        priority,
        pin_ttl,
        now,
        MAX_CACHE_SESSIONS,
    )
}

/// The whole body of [`open_session`], factored out over an explicit map,
/// draw source and `cap` so the saturation path (`None`) is testable
/// without having to fill the process-global registry with 4096
/// undrainable entries. `open_session` is a lock-acquire around this and
/// nothing else — there is no second copy of the sweep/evict/insert order.
///
/// Order is sweep -> evict -> draw, so a saturated registry draws nothing.
/// A draw of `0` or of a key already in the map is rejected; after
/// [`MAX_HANDLE_DRAWS`] rejected or failed draws the call returns `None`.
fn open_session_in(
    sessions: &mut HashMap<u64, SessionEntry>,
    draw: &mut dyn FnMut() -> Option<u64>,
    priority: u32,
    pin_ttl: Option<Duration>,
    now: Instant,
    cap: usize,
) -> Option<CacheSessionHandle> {
    sweep_expired(sessions, now);
    if !evict_lru_if_full(sessions, cap) {
        return None;
    }

    let mut h = None;
    for _ in 0..MAX_HANDLE_DRAWS {
        match draw() {
            // RNG failure: no weak fallback.
            None => return None,
            Some(v) if v != 0 && !sessions.contains_key(&v) => {
                h = Some(v);
                break;
            }
            Some(_) => {}
        }
    }
    let Some(h) = h else {
        tracing::error!(
            draws = MAX_HANDLE_DRAWS,
            "cache session handle: no acceptable draw"
        );
        return None;
    };
    let expires_at = expiry_from(now, pin_ttl.unwrap_or(DEFAULT_SESSION_TTL));
    sessions.insert(
        h,
        SessionEntry {
            token_paths: Vec::new(),
            priority,
            pin_ttl,
            last_touch: now,
            expires_at,
            pending_cleanup: false,
        },
    );
    Some(CacheSessionHandle(h))
}

/// Closes a cache session.
///
/// Removes its registry entry iff it holds no `token_paths` (nothing for a
/// future commit to release cache-side); otherwise marks it
/// `pending_cleanup` and leaves it in place (mark-then-drain — see module
/// docs). An unknown or already-expired-and-swept handle returns
/// `CloseOutcome::NotFound` — never panics.
// `dead_code`: same reason as `open_session` — no non-test caller until the
// verb logic lands in C3.
#[allow(dead_code)]
pub fn close_session(handle: CacheSessionHandle, now: Instant) -> CloseOutcome {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sweep_expired(&mut sessions, now);
    drop_or_mark(&mut sessions, handle.0)
}

/// Refreshes a cache session's liveness: updates `last_touch` to `now`, and
/// extends `expires_at` by the session's stored `pin_ttl` if `Some`,
/// otherwise re-arms the same `DEFAULT_SESSION_TTL` horizon used at
/// `open_session` (documented choice: an un-pinned session's expiry is a
/// liveness horizon that keeps sliding forward on activity, not a fixed
/// wall-clock deadline).
///
/// Returns whether the handle existed. Sweeps expired entries first.
///
/// A session already marked `pending_cleanup` is non-rescindable in this
/// commit: this returns `false` without touching `last_touch`/`expires_at`,
/// and does NOT un-mark the entry. Marks are only cleared by
/// `finalize_cleanup`. A caller seeing `false` should treat the session as
/// gone or going, and re-open if it still needs one.
// C4 gave this its first non-test caller: `handle_open` in `state.rs`, which
// touches a request's `engine.cache_session` handle. That caller lives in the
// `#[cfg(feature = "sycl")] mod driver`, so the allow is narrowed to the
// non-sycl build (same pattern as `handle.rs`) rather than left blanket — an
// orphaned verb now still warns in the config that actually has the caller.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn touch_session(handle: CacheSessionHandle, now: Instant) -> bool {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sweep_expired(&mut sessions, now);
    match sessions.get_mut(&handle.0) {
        Some(entry) if entry.pending_cleanup => false,
        Some(entry) => {
            // Clamp forward-only: `now` is caller-supplied and not
            // guaranteed monotonic across concurrent lock acquisitions, so
            // an out-of-order call must not regress a hot entry's liveness
            // clock backward (which could make it look like the oldest LRU
            // candidate).
            entry.last_touch = entry.last_touch.max(now);
            entry.expires_at = entry
                .expires_at
                .max(expiry_from(now, entry.pin_ttl.unwrap_or(DEFAULT_SESSION_TTL)));
            true
        }
        None => false,
    }
}

/// A single entry marked for cleanup by a future commit (C3): the drain
/// candidate's handle and the `token_paths` it still holds.
pub struct PendingCleanup {
    #[allow(dead_code)] // read by later commits (C3 drain logic)
    pub handle: CacheSessionHandle,
    #[allow(dead_code)] // read by later commits (C3 drain logic)
    pub token_paths: Vec<Vec<u32>>,
}

/// Snapshot every entry marked `pending_cleanup`, TAKING `token_paths` out of
/// each entry (`std::mem::take`, leaving the entry's `token_paths` empty
/// afterward — the entry itself stays present and still `pending_cleanup`
/// until a future `finalize_cleanup` removes it). Sweeps expired entries
/// first, like every other public op.
///
/// Does NOT clear the marks — the caller must call `finalize_cleanup` per
/// handle after actually releasing the cache-side state for its
/// `token_paths`. The registry mutex is released before this function
/// returns (the returned `Vec` owns its data), so callers are free to make
/// cache-side calls with the result without holding the registry lock.
///
/// At-most-once-per-snapshot contract: `token_paths` is TAKEN (not cloned)
/// on snapshot. A re-snapshot before an intervening `finalize_cleanup`
/// returns the entry again (still marked), but with an EMPTY `token_paths`
/// — callers must not assume repeated snapshots repeat the same release
/// work. This matters because the cache-side primitive the future C3 drain
/// step will call (`RadixTree::release_session_ref`) is a refcount
/// decrement, NOT idempotent: calling it twice for one logical release
/// under-counts and can incorrectly reset a shared path's priority while
/// another session is still actively using it at high priority. The C3
/// drain step must NOT call release/unpin per-path more than once for the
/// same logical drain; an empty `token_paths` on a re-snapshot is the
/// correct "already drained, nothing left to do" signal.
#[allow(dead_code)] // not yet called outside tests — consumed by C3
pub fn pending_cleanup(now: Instant) -> Vec<PendingCleanup> {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sweep_expired(&mut sessions, now);
    sessions
        .iter_mut()
        .filter(|(_, e)| e.pending_cleanup)
        .map(|(&h, e)| PendingCleanup {
            handle: CacheSessionHandle(h),
            token_paths: std::mem::take(&mut e.token_paths),
        })
        .collect()
}

/// Removes a drained entry. Call ONLY after cache-side release has been
/// issued for all of its `token_paths` (mirrors SGLang's
/// `SessionController` pattern of releasing cache state before deleting the
/// registry entry).
///
/// Guarded: requires `pending_cleanup == true` on the target entry before
/// removing. This is one of only two places allowed to remove an entry
/// (the other is `drop_or_mark`'s pathless-candidate branch), so it must be
/// the most guarded, not the least — a misrouted handle must not destroy a
/// live, unmarked session's bookkeeping. If the entry exists but is NOT
/// marked, returns `false` without removing it (same as "not found" from the
/// caller's perspective, but distinct internally: "exists, refused" vs.
/// "doesn't exist").
///
/// Returns whether the handle existed AND was marked (and was therefore
/// removed).
///
/// `false` therefore also covers "already gone": once `pending_cleanup` has
/// drained an entry's `token_paths`, that entry is pathless and so becomes
/// droppable by the ordinary paths (`drop_or_mark` on sweep/close, or
/// `evict_lru_if_full`'s pass 1) before its `finalize_cleanup` arrives. That
/// is benign, not an invariant bypass: this function does nothing beyond
/// `remove`, so a direct removal skips no finalize-specific work, and
/// handles are monotonic and never reused, so there is no ABA risk of
/// finalizing a *different* session. A C3 caller must treat `false` as
/// "nothing left to do", not as an error.
#[allow(dead_code)] // not yet called outside tests — consumed by C3
pub fn finalize_cleanup(handle: CacheSessionHandle) -> bool {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match sessions.get(&handle.0) {
        Some(e) if e.pending_cleanup => {
            sessions.remove(&handle.0);
            true
        }
        _ => false,
    }
}

/// Snapshot of one live session's registry-side state: priority, its stored
/// pin TTL (if any), and a **clone** of its `token_paths`.
///
/// Unlike [`pending_cleanup`] (which TAKES `token_paths`, emptying the
/// entry), this clones — the pin/priority/demote verbs this snapshot serves
/// must not release the session's attribution of its own paths; only the
/// mark-then-drain machinery's own take does that.
///
/// `#[allow(dead_code)]`: not yet called outside tests in production — the
/// only non-test caller (`cache_session_verbs`) has no caller of its own
/// until C4 wires the request path to it.
#[allow(dead_code)]
pub struct SessionSnapshot {
    pub priority: u32,
    pub pin_ttl: Option<Duration>,
    pub token_paths: Vec<Vec<u32>>,
}

/// Reads back a live session's registry state. Sweeps expired entries
/// first, like every other public op. Refuses (returns `None`) for an
/// unknown handle OR one already marked `pending_cleanup` — mirroring
/// `touch_session`'s refusal, since a draining session's state is no longer
/// a live thing for a verb to act on.
/// `#[allow(dead_code)]`: same reason as `open_session` — no non-test caller
/// until C4.
#[allow(dead_code)]
pub fn session_snapshot(handle: CacheSessionHandle, now: Instant) -> Option<SessionSnapshot> {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sweep_expired(&mut sessions, now);
    match sessions.get(&handle.0) {
        Some(e) if !e.pending_cleanup => Some(SessionSnapshot {
            priority: e.priority,
            pin_ttl: e.pin_ttl,
            token_paths: e.token_paths.clone(),
        }),
        _ => None,
    }
}

/// Outcome of [`record_path`].
/// `#[allow(dead_code)]`: same reason as `open_session` — no non-test caller
/// until C4.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordOutcome {
    Inserted,
    Duplicate,
    NotFound,
}

/// Appends `path` to a live, non-draining session's `token_paths` iff it is
/// not already present. Single lock trip — callers must NOT pre-check
/// membership themselves (that would be a TOCTOU race against a concurrent
/// `record_path`/close on the same handle). Refuses `NotFound` for an
/// unknown OR `pending_cleanup` handle. Sweeps expired entries first.
/// `#[allow(dead_code)]`: same reason as `open_session` — no non-test caller
/// until C4.
#[allow(dead_code)]
pub fn record_path(handle: CacheSessionHandle, path: &[u32], now: Instant) -> RecordOutcome {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sweep_expired(&mut sessions, now);
    match sessions.get_mut(&handle.0) {
        Some(e) if !e.pending_cleanup => {
            if e.token_paths.iter().any(|p| p.as_slice() == path) {
                RecordOutcome::Duplicate
            } else {
                e.token_paths.push(path.to_vec());
                RecordOutcome::Inserted
            }
        }
        _ => RecordOutcome::NotFound,
    }
}

/// Raises a session's stored `priority` via max (no lowering verb exists,
/// matching `RadixTree::acquire_session_ref`'s own `fetch_max` semantics),
/// returning `(effective_priority, cloned token_paths)` in one lock trip.
/// `None` for an unknown OR `pending_cleanup` handle. Sweeps expired
/// entries first.
/// `#[allow(dead_code)]`: same reason as `open_session` — no non-test caller
/// until C4.
#[allow(dead_code)]
pub fn raise_session_priority(
    handle: CacheSessionHandle,
    priority: u32,
    now: Instant,
) -> Option<(u32, Vec<Vec<u32>>)> {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sweep_expired(&mut sessions, now);
    match sessions.get_mut(&handle.0) {
        Some(e) if !e.pending_cleanup => {
            e.priority = e.priority.max(priority);
            Some((e.priority, e.token_paths.clone()))
        }
        _ => None,
    }
}

/// Test-only injection point: production `open_session` never sets
/// non-empty `token_paths` yet (that lands with the verb logic in C3), but
/// mark-then-drain / cleanup-drain tests need a way to construct a session
/// that still holds cache-side state. Returns whether the handle existed.
#[cfg(test)]
pub fn set_token_paths_for_test(handle: CacheSessionHandle, token_paths: Vec<Vec<u32>>) -> bool {
    let reg = registry();
    let mut sessions = reg
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match sessions.get_mut(&handle.0) {
        Some(e) => {
            e.token_paths = token_paths;
            true
        }
        None => false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // Small stand-in for MAX_CACHE_SESSIONS so the LRU eviction test doesn't
    // need thousands of iterations. Calls the exact same `evict_lru_if_full`
    // the production path uses, just with a smaller `cap` argument.
    const SMALL_CAP: usize = 4;

    /// A *middle* handle in insertion order, used as the intended LRU victim
    /// so that "oldest by `last_touch`" and "oldest by insertion order"
    /// disagree. Without this, an implementation that ignored `last_touch`
    /// and evicted in insertion order would pass the LRU tests.
    const VICTIM: u64 = 2;

    /// Handle returned by the test draw closure of a local (non-global)
    /// `open_session_in` harness. Above every pre-seeded key so a successful
    /// open is an insert rather than an overwrite of a seeded entry.
    const FRESH_HANDLE_BASE: u64 = 100;

    /// Reads an entry's two liveness clocks and releases the registry lock
    /// before returning, so a caller's failing assert cannot panic while
    /// holding the process-global mutex. Asserting under that lock poisons
    /// it for every *other* `#[test]` in the process, turning one real
    /// failure into a cascade of unrelated "registry poisoned" failures
    /// that hides which invariant actually broke.
    fn clocks_of(handle: CacheSessionHandle) -> (Instant, Instant) {
        let reg = registry();
        let sessions = reg
            .sessions
            .lock()
            .expect("cache session registry poisoned");
        let entry = sessions.get(&handle.0).expect("entry must still be present");
        (entry.last_touch, entry.expires_at)
    }

    /// Serializes the tests that call the process-global `pending_cleanup`.
    ///
    /// `pending_cleanup` TAKES `token_paths` out of *every* marked entry in
    /// the shared registry, including entries owned by other tests running
    /// in parallel. Without this guard, a sibling test's `pending_cleanup`
    /// call landing between one test's `close_session` (which marks) and its
    /// own first snapshot would drain the paths first, so the snapshot would
    /// see an empty `token_paths` — a genuine cross-test flake, not a real
    /// regression. Poison is deliberately ignored (`into_inner`): this
    /// mutex guards nothing but test ordering, so one failing test must not
    /// cascade into its siblings.
    pub(crate) fn drain_guard() -> std::sync::MutexGuard<'static, ()> {
        static DRAIN_LOCK: Mutex<()> = Mutex::new(());
        let guard = DRAIN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Clean slate, under the lock. Mutual exclusion alone is NOT enough:
        // a `#[test]` that opens a pathful session and never closes it (most
        // of the verb tests — they assert on a verb's return value, not on
        // teardown) leaves that entry in the registry *after* it releases
        // this lock. Every later holder's `pending_cleanup`/`sweep_expired`
        // then walks that residue too — it sweeps and TAKES `token_paths`
        // from *every* entry, not just the caller's — so absolute assertions
        // like `report.paths == 1` silently become "1 + whatever every test
        // that happened to be scheduled before me left behind". That is
        // order-dependent, hence the intermittent, moves-between-tests
        // failures observed at high `--test-threads`. Clearing on acquire
        // makes each holder's view of the registry depend only on what it
        // itself created. This only ever drops test-owned bookkeeping —
        // `SessionEntry`s — and never touches any `laiath-cache` state.
        //
        // The corollary this imposes: EVERY test that touches the
        // process-global registry must take this guard, or a clear here will
        // yank the map out from under an unguarded sibling mid-test.
        registry()
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        guard
    }

    #[test]
    fn parse_handle_accepts_plain_and_trimmed_numbers() {
        assert_eq!(parse_handle("7"), Some(CacheSessionHandle(7)));
        assert_eq!(parse_handle(" 7 "), Some(CacheSessionHandle(7)));
    }

    #[test]
    fn parse_handle_rejects_malformed_input_without_panicking() {
        assert_eq!(parse_handle(""), None);
        assert_eq!(parse_handle("abc"), None);
        assert_eq!(parse_handle("7x"), None);
        assert_eq!(parse_handle("-1"), None);
        assert_eq!(parse_handle("0"), None);
        // Overflows u64 -- must fail to parse, not panic.
        assert_eq!(parse_handle("99999999999999999999"), None);
    }

    /// D8 guard: a UUID-shaped string (as would appear in a request-log
    /// UUID) is never a valid `engine.cache_session` handle. `parse_handle`
    /// only accepts a plain `u64`; a uuid-simple (no-dashes) all-digit
    /// string of length 32 overflows `u64` and fails to parse, and a
    /// representative uuid-simple string containing hex letters fails for
    /// the same non-numeric reason. This pins the structural closure of
    /// the D8 threat model (request-log UUID leaking into session lookup)
    /// as an enforced invariant.
    #[test]
    fn d8_uuid_shaped_string_is_never_a_valid_handle() {
        // 32 ASCII digits -- uuid-simple shape, but overflows u64.
        assert_eq!(parse_handle(&"1".repeat(32)), None);
        // A representative uuid-simple string (hex digits, no dashes).
        assert_eq!(parse_handle("a1b2c3d4e5f60718293a4b5c6d7e8f90"), None);
    }

    #[test]
    fn open_session_returns_distinct_handles() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let a = open_session(0, None, t0).unwrap();
        let b = open_session(0, None, t0).unwrap();
        assert_ne!(a.0, b.0);
    }

    #[test]
    fn close_session_existing_then_gone() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert_eq!(close_session(h, t0), CloseOutcome::Removed);
        assert_eq!(close_session(h, t0), CloseOutcome::NotFound);
    }

    #[test]
    fn unknown_handle_never_panics() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let bogus = CacheSessionHandle(u64::MAX);
        assert_eq!(close_session(bogus, t0), CloseOutcome::NotFound);
        assert!(!touch_session(bogus, t0));
    }

    #[test]
    fn lru_eviction_evicts_least_recently_touched() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();

        // Fill to capacity, each with a distinct last_touch, oldest first.
        for i in 0..SMALL_CAP as u64 {
            evict_lru_if_full(&mut sessions, SMALL_CAP);
            sessions.insert(
                i,
                SessionEntry {
                    token_paths: Vec::new(),
                    priority: 0,
                    pin_ttl: None,
                    last_touch: t0 + Duration::from_secs(i),
                    expires_at: t0 + Duration::from_secs(3600),
                    pending_cleanup: false,
                },
            );
        }
        assert_eq!(sessions.len(), SMALL_CAP);

        // Touch every entry except `VICTIM`, making `VICTIM` the oldest by
        // `last_touch` while it sits in the *middle* of insertion order.
        for i in 0..SMALL_CAP as u64 {
            if i == VICTIM {
                continue;
            }
            sessions.get_mut(&i).unwrap().last_touch = t0 + Duration::from_secs(100 + i);
        }

        // Inserting one more over capacity must evict `VICTIM` (the
        // least-recently-touched), not an arbitrary entry and not the
        // first-inserted one.
        evict_lru_if_full(&mut sessions, SMALL_CAP);
        sessions.insert(
            SMALL_CAP as u64,
            SessionEntry {
                token_paths: Vec::new(),
                priority: 0,
                pin_ttl: None,
                last_touch: t0 + Duration::from_secs(200),
                expires_at: t0 + Duration::from_secs(3600),
                pending_cleanup: false,
            },
        );

        assert_eq!(sessions.len(), SMALL_CAP);
        assert!(
            !sessions.contains_key(&VICTIM),
            "least-recently-touched entry should have been evicted"
        );
        for i in 0..=SMALL_CAP as u64 {
            if i == VICTIM {
                continue;
            }
            assert!(sessions.contains_key(&i));
        }
    }

    #[test]
    fn lazy_expiry_sweeps_on_next_operation() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        // Pin TTL of 1ms so it's already expired by t0 + 10ms.
        let h = open_session(0, Some(Duration::from_millis(1)), t0).unwrap();
        let t1 = t0 + Duration::from_millis(10);

        // Still present in the map at this point — nothing has run since
        // `open_session`. The first operation at t1 is what sweeps it, so
        // the lookup inside that same call already misses.
        assert!(session_snapshot(h, t1).is_none());
        // A second registry operation confirms it was removed from the map,
        // not merely filtered out of one read.
        assert!(!touch_session(h, t1));
    }

    #[test]
    fn touch_extends_expiry_by_pin_ttl() {
        let _guard = drain_guard();
        // Hour-scale TTL, not millisecond-scale: `#[test]` fns share the one
        // process-global registry and every public op sweeps *all* entries at
        // the caller's `now`. A short TTL here would let a sibling test that
        // happens to start tens of ms later sweep this entry out from under
        // us before the touch — a real cross-test flake. An hour-scale TTL is
        // wider than any plausible scheduling skew while keeping the
        // arithmetic fully deterministic (no sleeps).
        let ttl = Duration::from_secs(3600);
        let t0 = Instant::now();
        let h = open_session(0, Some(ttl), t0).unwrap();
        let t1 = t0 + Duration::from_secs(600);
        assert!(touch_session(h, t1));
        // t2 = t0+65min is strictly past the original t0+60min deadline but
        // strictly inside the refreshed t1+60min = t0+70min window. Chosen
        // off the boundary deliberately: a no-op `touch_session` must fail
        // this assert regardless of whether the sweep predicate uses `<=` or
        // `<`.
        let t2 = t1 + Duration::from_secs(3300);
        assert!(session_snapshot(h, t2).is_some());
    }

    #[test]
    fn open_session_with_huge_ttl_does_not_panic() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, Some(Duration::MAX), t0);
        assert!(h.is_some());
        // Registry mutex must still be usable — proves the overflow didn't
        // poison it.
        assert!(open_session(0, None, t0).is_some());
    }

    #[test]
    fn touch_session_with_huge_ttl_does_not_panic() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, Some(Duration::MAX), t0).unwrap();
        assert!(touch_session(h, t0));
        // Registry mutex must still be usable — proves the overflow didn't
        // poison it.
        assert!(open_session(0, None, t0).is_some());
    }

    #[test]
    fn sweep_marks_pathful_entry_instead_of_removing() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        sessions.insert(
            1,
            SessionEntry {
                token_paths: vec![vec![1, 2, 3]],
                priority: 0,
                pin_ttl: None,
                last_touch: t0,
                expires_at: t0, // already expired at t0
                pending_cleanup: false,
            },
        );
        let t1 = t0 + Duration::from_secs(1);
        sweep_expired(&mut sessions, t1);
        let entry = sessions.get(&1).expect("pathful entry must not be removed");
        assert!(entry.pending_cleanup);
        assert_eq!(entry.token_paths, vec![vec![1, 2, 3]]);
    }

    #[test]
    fn sweep_drops_pathless_entry() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        sessions.insert(
            1,
            SessionEntry {
                token_paths: Vec::new(),
                priority: 0,
                pin_ttl: None,
                last_touch: t0,
                expires_at: t0, // already expired at t0
                pending_cleanup: false,
            },
        );
        let t1 = t0 + Duration::from_secs(1);
        sweep_expired(&mut sessions, t1);
        assert!(
            !sessions.contains_key(&1),
            "pathless expired entry should have been removed, not merely marked"
        );
    }

    #[test]
    fn lru_finds_droppable_victim_without_marking_pathful_candidates() {
        // Two-pass algorithm: pass 1 is a side-effect-free search for the
        // first droppable (pathless) candidate in LRU order. If one exists
        // anywhere, it alone is removed and NOTHING else gets marked -- in
        // particular, a pathful candidate that sorts *before* the droppable
        // one in LRU order (here, the oldest handle 0) must not be
        // needlessly condemned just because the search happened to scan it
        // first.
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        // Insertion order below is deliberately the REVERSE of `last_touch`
        // order: the two youngest entries go in first, then the intended
        // droppable victim, then the oldest (pathful) one last. An
        // implementation that evicted in insertion order (or in arbitrary
        // hash order) would remove one of handles 2/3 here instead, failing
        // the asserts below.
        for i in 2..SMALL_CAP as u64 {
            sessions.insert(
                i,
                SessionEntry {
                    token_paths: Vec::new(),
                    priority: 0,
                    pin_ttl: None,
                    last_touch: t0 + Duration::from_secs(i),
                    expires_at: t0 + Duration::from_secs(3600),
                    pending_cleanup: false,
                },
            );
        }
        // Second-oldest candidate has empty token_paths -> the droppable
        // victim, should be removed.
        sessions.insert(
            1,
            SessionEntry {
                token_paths: Vec::new(),
                priority: 0,
                pin_ttl: None,
                last_touch: t0 + Duration::from_secs(1),
                expires_at: t0 + Duration::from_secs(3600),
                pending_cleanup: false,
            },
        );
        // Oldest candidate has non-empty token_paths -> scanned first by the
        // search, but must NOT be marked: the droppable candidate at handle
        // 1 makes marking anything unnecessary.
        sessions.insert(
            0,
            SessionEntry {
                token_paths: vec![vec![9]],
                priority: 0,
                pin_ttl: None,
                last_touch: t0,
                expires_at: t0 + Duration::from_secs(3600),
                pending_cleanup: false,
            },
        );
        assert_eq!(sessions.len(), SMALL_CAP);

        assert!(evict_lru_if_full(&mut sessions, SMALL_CAP));
        // Only the droppable candidate is gone -- room was made without
        // marking anything.
        assert_eq!(sessions.len(), SMALL_CAP - 1);
        assert!(
            !sessions.contains_key(&1),
            "second-oldest, pathless candidate should have been evicted"
        );
        let oldest = sessions
            .get(&0)
            .expect("pathful entry scanned first must stay in place");
        assert!(
            !oldest.pending_cleanup,
            "a droppable victim existed elsewhere; the oldest pathful candidate must not be marked"
        );
        for i in 2..SMALL_CAP as u64 {
            assert!(
                !sessions.get(&i).unwrap().pending_cleanup,
                "handle {i} must not have been marked either"
            );
        }
    }

    #[test]
    fn open_session_returns_none_when_every_entry_is_marked() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        for i in 0..SMALL_CAP as u64 {
            sessions.insert(
                i,
                SessionEntry {
                    token_paths: vec![vec![i as u32]],
                    priority: 0,
                    pin_ttl: None,
                    last_touch: t0 + Duration::from_secs(i),
                    expires_at: t0 + Duration::from_secs(3600),
                    pending_cleanup: false,
                },
            );
        }
        assert_eq!(sessions.len(), SMALL_CAP);
        // Goes through `open_session`'s own body (`open_session_in`), not
        // `evict_lru_if_full` directly: the claim under test is that the
        // eviction failure is propagated as `None` rather than swallowed.
        let mut calls = 0u32;
        let mut draw = || {
            calls += 1;
            Some(FRESH_HANDLE_BASE)
        };
        assert!(
            open_session_in(&mut sessions, &mut draw, 0, None, t0, SMALL_CAP).is_none(),
            "every candidate is undrainable; open must refuse with None"
        );
        // Every entry ends up marked, none removed, nothing inserted.
        assert_eq!(sessions.len(), SMALL_CAP);
        for i in 0..SMALL_CAP as u64 {
            assert!(sessions.get(&i).unwrap().pending_cleanup);
        }
        // The refusal must not draw a handle.
        assert_eq!(calls, 0);
    }

    fn sample_entry(t0: Instant) -> SessionEntry {
        SessionEntry {
            token_paths: Vec::new(),
            priority: 0,
            pin_ttl: None,
            last_touch: t0,
            expires_at: t0 + Duration::from_secs(3600),
            pending_cleanup: false,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn open_session_in_rejects_zero_and_colliding_draws() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        sessions.insert(5, sample_entry(t0));
        let seq = [0u64, 5, 7];
        let mut calls = 0usize;
        let mut draw = || {
            let v = seq[calls];
            calls += 1;
            Some(v)
        };
        let h = open_session_in(&mut sessions, &mut draw, 0, None, t0, SMALL_CAP * 4)
            .expect("third draw is acceptable");
        assert_eq!(h.0, 7);
        assert_eq!(calls, 3);
        assert!(sessions.contains_key(&7) && sessions.contains_key(&5));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn open_session_in_gives_up_after_max_draws() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        let mut calls = 0usize;
        let mut draw = || {
            calls += 1;
            Some(0u64)
        };
        assert!(open_session_in(&mut sessions, &mut draw, 0, None, t0, SMALL_CAP).is_none());
        assert_eq!(calls, MAX_HANDLE_DRAWS);
        assert!(sessions.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn open_session_in_rng_failure_inserts_nothing() {
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        let mut draw = || None;
        assert!(open_session_in(&mut sessions, &mut draw, 0, None, t0, SMALL_CAP).is_none());
        assert!(sessions.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn open_session_production_handles_are_distinct_nonzero() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let a = open_session(0, None, t0).unwrap();
        let b = open_session(0, None, t0).unwrap();
        assert_ne!(a.0, 0);
        assert_ne!(b.0, 0);
        assert_ne!(a, b);
        close_session(a, t0);
        close_session(b, t0);
    }

    #[test]
    fn open_session_returns_some_when_a_droppable_victim_exists() {
        // Positive control for the test above: same saturated-map harness,
        // but with one pathless (droppable) entry, so the refusal above is
        // attributable to undrainability and not to `open_session_in`
        // refusing whenever the map is at `cap`.
        let t0 = Instant::now();
        let mut sessions: HashMap<u64, SessionEntry> = HashMap::new();
        for i in 0..SMALL_CAP as u64 {
            sessions.insert(
                i,
                SessionEntry {
                    token_paths: if i == 0 {
                        Vec::new()
                    } else {
                        vec![vec![i as u32]]
                    },
                    priority: 0,
                    pin_ttl: None,
                    last_touch: t0 + Duration::from_secs(i),
                    expires_at: t0 + Duration::from_secs(3600),
                    pending_cleanup: false,
                },
            );
        }
        // Draw source returns a value above the pre-seeded keys so the new
        // entry is an insert, not an overwrite of one of them.
        let mut calls = 0u32;
        let mut draw = || {
            calls += 1;
            Some(FRESH_HANDLE_BASE)
        };
        let h = open_session_in(&mut sessions, &mut draw, 0, None, t0, SMALL_CAP)
            .expect("a droppable victim exists; open must succeed");
        assert_eq!(h.0, FRESH_HANDLE_BASE);
        assert_eq!(calls, 1);
        assert!(
            !sessions.contains_key(&0),
            "the droppable victim was evicted"
        );
        assert_eq!(sessions.len(), SMALL_CAP);
    }

    #[test]
    fn pending_cleanup_takes_not_clones_token_paths() {
        // `None` TTL (= DEFAULT_SESSION_TTL, 24h) rather than an hour-scale
        // one: `#[test]` fns share the process-global registry and run in
        // parallel, and `touch_extends_expiry_by_pin_ttl` drives a sweep at
        // `now = t0 + 70min`. An hour-scale TTL here would let that sibling
        // sweep this entry out in the window between `open_session` and
        // `set_token_paths_for_test` (while it is still pathless, i.e.
        // droppable) — a real cross-test flake.
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![7, 8]]));
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);

        // First snapshot: the handle is present, still marked, and reports
        // the real token_paths -- this is the drain work a future C3 caller
        // would act on.
        let first = pending_cleanup(t0);
        let first_entry = first
            .iter()
            .find(|p| p.handle.0 == h.0)
            .expect("first drain must report the entry");
        assert_eq!(first_entry.token_paths, vec![vec![7, 8]]);

        // Second snapshot before an intervening `finalize_cleanup`: the
        // entry is taken, not cloned, so it must still appear (still
        // marked, not silently dropped) but with EMPTY token_paths -- the
        // correct "already drained, nothing left to release" signal. If
        // this were a clone, the second call would wrongly report the same
        // paths again, and a real C3 caller would double-release cache-side
        // state (a refcount decrement, not idempotent).
        let second = pending_cleanup(t0);
        let second_entry = second
            .iter()
            .find(|p| p.handle.0 == h.0)
            .expect("entry must still be reported as marked on a re-snapshot");
        assert!(
            second_entry.token_paths.is_empty(),
            "token_paths must have been taken by the first snapshot, not repeated"
        );

        assert!(finalize_cleanup(h));
        let after = pending_cleanup(t0);
        assert!(!after.iter().any(|p| p.handle.0 == h.0));
    }

    #[test]
    fn finalize_cleanup_removes_marked_entry() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        // `None` TTL for the cross-test-sweep reason documented on
        // `pending_cleanup_takes_not_clones_token_paths`.
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![1]]));
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);
        assert!(finalize_cleanup(h));
        assert!(session_snapshot(h, t0).is_none());
    }

    #[test]
    fn finalize_cleanup_unknown_handle_returns_false() {
        let _guard = drain_guard();
        let bogus = CacheSessionHandle(u64::MAX);
        assert!(!finalize_cleanup(bogus));
    }

    #[test]
    fn close_session_marks_when_token_paths_present() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        // `None` TTL for the cross-test-sweep reason documented on
        // `pending_cleanup_takes_not_clones_token_paths`.
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![4, 5]]));
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);
        // Entry still present, but `session_snapshot` now refuses it (like
        // `touch_session`) since it is `pending_cleanup` -- presence is
        // instead proven below via `pending_cleanup`'s own output.
        assert!(session_snapshot(h, t0).is_none());
        // Appears in pending_cleanup's output.
        let pending = pending_cleanup(t0);
        assert!(pending.iter().any(|p| p.handle.0 == h.0));
        // Clean up so this test doesn't leak a permanently-marked entry into
        // the shared process-global registry for later test runs.
        assert!(finalize_cleanup(h));
    }

    #[test]
    fn pending_cleanup_excludes_unmarked_sessions() {
        let _guard = drain_guard();
        // `None` TTL for the cross-test-sweep reason documented on
        // `pending_cleanup_takes_not_clones_token_paths`.
        let t0 = Instant::now();
        let marked = open_session(0, None, t0).unwrap();
        let open = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(marked, vec![vec![1]]));
        assert!(set_token_paths_for_test(open, vec![vec![2]]));
        assert_eq!(
            close_session(marked, t0),
            CloseOutcome::MarkedPendingCleanup
        );

        let pending = pending_cleanup(t0);
        assert!(
            pending.iter().any(|p| p.handle.0 == marked.0),
            "marked session must appear"
        );
        assert!(
            !pending.iter().any(|p| p.handle.0 == open.0),
            "still-open, unmarked session must not appear"
        );

        // Clean up so neither entry leaks into later test runs.
        assert!(finalize_cleanup(marked));
        assert_eq!(close_session(open, t0), CloseOutcome::MarkedPendingCleanup);
        assert!(finalize_cleanup(open));
    }

    #[test]
    fn touch_session_fails_on_pending_cleanup_entry() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![3]]));
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);

        let (before_touch, before_expiry) = clocks_of(h);

        let t1 = t0 + Duration::from_secs(1);
        assert!(
            !touch_session(h, t1),
            "touch_session must refuse a pending-cleanup entry"
        );

        // `clocks_of` also proves the marked entry is still present (it
        // `expect`s the lookup) — a refusal must not remove it.
        let (after_touch, after_expiry) = clocks_of(h);
        assert_eq!(
            after_touch, before_touch,
            "touch_session must not have touched last_touch"
        );
        assert_eq!(
            after_expiry, before_expiry,
            "touch_session must not have touched expires_at"
        );

        // Clean up.
        assert!(finalize_cleanup(h));
    }

    /// Both liveness clocks written by `touch_session` — `last_touch` AND
    /// `expires_at` — must be forward-only. `expires_at` is asserted
    /// separately rather than assumed to follow from `last_touch`: they are
    /// two independent `.max(...)` writes, and a mutation dropping the clamp
    /// on only one of them must fail this test.
    #[test]
    fn touch_session_liveness_clocks_are_monotonic() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        let t_later = t0 + Duration::from_millis(100);
        assert!(touch_session(h, t_later));
        let (touch_at_later, expiry_at_later) = clocks_of(h);

        // An earlier `now` than the last successful touch must not regress
        // either of the entry's liveness clocks backward.
        let t_earlier = t0 + Duration::from_millis(50);
        assert!(touch_session(h, t_earlier));
        let (touch_after, expiry_after) = clocks_of(h);

        assert!(
            touch_after >= t_later,
            "last_touch must not have regressed to the earlier `now`"
        );
        assert_eq!(
            touch_after, touch_at_later,
            "last_touch must be unchanged by a backward-dated touch"
        );
        assert_eq!(
            expiry_after, expiry_at_later,
            "expires_at must not have regressed to the earlier `now` + TTL"
        );

        // Clean up.
        assert_eq!(close_session(h, t0), CloseOutcome::Removed);
    }

    #[test]
    fn finalize_cleanup_refuses_unmarked_entry() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        // Give it token_paths so an accidental removal would be visible as
        // more than just "an expired/pathless entry going away on its own".
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![4]]));

        assert!(
            !finalize_cleanup(h),
            "finalize_cleanup must refuse an entry that isn't marked pending_cleanup"
        );
        assert!(
            session_snapshot(h, t0).is_some(),
            "unmarked entry must not have been removed"
        );

        // Clean up.
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);
        assert!(finalize_cleanup(h));
    }

    #[test]
    fn record_path_inserts_then_dedups() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert_eq!(record_path(h, &[7, 8], t0), RecordOutcome::Inserted);
        assert_eq!(
            record_path(h, &[7, 8], t0),
            RecordOutcome::Duplicate,
            "membership is decided inside the same lock trip as the insert"
        );
        assert_eq!(record_path(h, &[7, 9], t0), RecordOutcome::Inserted);
        let snap = session_snapshot(h, t0).unwrap();
        assert_eq!(snap.token_paths, vec![vec![7, 8], vec![7, 9]]);

        // Clean up.
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);
        assert!(finalize_cleanup(h));
    }

    #[test]
    fn record_path_refuses_unknown_handle() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        assert_eq!(
            record_path(CacheSessionHandle(u64::MAX), &[1], t0),
            RecordOutcome::NotFound
        );
    }

    /// The marked-but-still-present refusal branch. Not reachable from
    /// `cache_session_verbs::attach_path` (every verb drains first, which
    /// finalizes the entry outright), so it must be covered here.
    #[test]
    fn record_path_refuses_a_marked_session() {
        // Calls `pending_cleanup()`, which is process-global: same guard
        // convention as `pending_cleanup_takes_not_clones_token_paths`.
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert_eq!(record_path(h, &[1, 2], t0), RecordOutcome::Inserted);
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);

        assert_eq!(
            record_path(h, &[3, 4], t0),
            RecordOutcome::NotFound,
            "a draining session must not accept new paths"
        );
        // And the marked entry's own path list was not mutated.
        let pending = pending_cleanup(t0);
        let paths: Vec<Vec<u32>> = pending
            .into_iter()
            .filter(|p| p.handle.0 == h.0)
            .flat_map(|p| p.token_paths)
            .collect();
        assert_eq!(paths, vec![vec![1, 2]]);

        // Clean up.
        assert!(finalize_cleanup(h));
    }

    #[test]
    fn raise_session_priority_is_max_high_water() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![1]]));

        let (p, paths) = raise_session_priority(h, 7, t0).unwrap();
        assert_eq!(p, 7);
        assert_eq!(paths, vec![vec![1]], "returns a CLONE of the path list");

        // Lowering is not a thing: max high-water only.
        let (p, _) = raise_session_priority(h, 3, t0).unwrap();
        assert_eq!(p, 7, "a lower request must not lower the stored priority");
        let (p, _) = raise_session_priority(h, 9, t0).unwrap();
        assert_eq!(p, 9);

        // The clone did not empty the session's own path list.
        assert_eq!(session_snapshot(h, t0).unwrap().token_paths, vec![vec![1]]);

        // Clean up.
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);
        assert!(finalize_cleanup(h));
    }

    /// Companion to `record_path_refuses_a_marked_session` — same
    /// unreachable-from-the-verb-layer branch.
    #[test]
    fn raise_session_priority_refuses_a_marked_session() {
        let _guard = drain_guard();
        let t0 = Instant::now();
        let h = open_session(0, None, t0).unwrap();
        assert!(set_token_paths_for_test(h, vec![vec![2]]));
        assert_eq!(close_session(h, t0), CloseOutcome::MarkedPendingCleanup);

        assert!(
            raise_session_priority(h, 5, t0).is_none(),
            "a draining session's priority is no longer a live thing to raise"
        );
        assert!(raise_session_priority(CacheSessionHandle(u64::MAX), 5, t0).is_none());

        // Clean up.
        let _ = pending_cleanup(t0);
        assert!(finalize_cleanup(h));
    }

    /// D9 layering gate: `cache_session.rs` must never name a
    /// `laiath_cache` type. A `SessionEntry` maps a handle to token paths
    /// (`Vec<Vec<u32>>`) only — never a cache resource identity
    /// (`BlockId` / `GdnSlotId` / `DiskId`).
    ///
    /// This asserts against this file's own source text rather than being a
    /// comment-only marker, so the invariant actually fails the build when a
    /// future edit violates it. Doc-comment prose may mention the crate name
    /// (the module docs do); only *code* lines are checked.
    ///
    /// The needles are assembled with `concat!` so this test's own source
    /// lines cannot match themselves.
    #[test]
    fn d9_layering_gate() {
        let src = include_str!("cache_session.rs");
        let needles = [
            concat!("laiath", "_cache"),
            concat!("Block", "Id"),
            concat!("Gdn", "SlotId"),
            concat!("Disk", "Id"),
        ];
        for (lineno, line) in src.lines().enumerate() {
            let trimmed = line.trim_start();
            // Doc/line comments are prose, not layering violations.
            if trimmed.starts_with("//") {
                continue;
            }
            for needle in needles {
                assert!(
                    !line.contains(needle),
                    "D9 violation: cache_session.rs:{} names `{}` in code: {}",
                    lineno + 1,
                    needle,
                    line.trim()
                );
            }
        }
    }

    /// D9 gate 2 hardening: `SessionEntry`'s field set -- both NAMES and
    /// TYPES -- is exactly the current, known-safe set (all token-path
    /// bookkeeping, never a `laiath_cache` resource handle). Extracted from
    /// this file's own source text (not a duplicated hand-maintained list of
    /// types) so a new field, or a silently retyped existing one, is caught
    /// even if the new type happens to dodge the needle list above (e.g. a
    /// type alias).
    #[test]
    fn d9_layering_gate_session_entry_field_allowlist() {
        let src = include_str!("cache_session.rs");
        let marker = "struct SessionEntry {";
        let start = src
            .find(marker)
            .expect("SessionEntry struct definition must exist");
        let body = &src[start + marker.len()..];

        // Terminate on the struct's own closing brace -- the line that is
        // EXACTLY `}` (this is a top-level struct, so its closer is at
        // column 0). A bare `body.find('}')` would instead stop at the
        // first brace anywhere, including one inside a field's doc comment
        // (e.g. ``/// see `Foo{bar}` ``) or attribute, silently truncating
        // the parsed field list -- which would let a NEW field hide behind
        // such a comment while the assertion below still saw exactly the
        // six expected names.
        let mut fields: Vec<(String, String)> = Vec::new();
        let mut closed = false;
        for line in body.lines() {
            let trimmed = line.trim();
            if trimmed == "}" {
                closed = true;
                break;
            }
            if trimmed.starts_with("//") || trimmed.is_empty() {
                continue;
            }

            // D1: an attribute-prefixed line must still be parsed as a
            // field if a field follows the attribute's closing `]` on the
            // SAME line (e.g. `#[allow(dead_code)] blocks: Vec<BlkRef>,`).
            // Only a bare, attribute-only line (nothing after `]`) is
            // skipped -- that's the common case of an attribute on its own
            // line, immediately above the field it applies to.
            let mut content = trimmed;
            while content.starts_with("#[") {
                match content.find(']') {
                    Some(idx) => content = content[idx + 1..].trim_start(),
                    None => break,
                }
            }
            if content.is_empty() {
                continue;
            }

            // D2: this file's style is one field per line -- a field line
            // must have exactly one top-level `:` (a `::` path separator
            // inside the type, e.g. `std::time::Duration`, does not count
            // as one). More than one is a multi-field line the old
            // `.split(':').next()` under-counted; reject it outright rather
            // than silently recording only the first name.
            let colon_count = {
                let chars: Vec<char> = content.chars().collect();
                let mut count = 0usize;
                let mut i = 0usize;
                while i < chars.len() {
                    if chars[i] == ':' {
                        if i + 1 < chars.len() && chars[i + 1] == ':' {
                            i += 2;
                            continue;
                        }
                        count += 1;
                    }
                    i += 1;
                }
                count
            };
            assert_eq!(
                colon_count, 1,
                "d9_layering_gate_session_entry_field_allowlist found a \
                 SessionEntry field line with {colon_count} top-level ':' \
                 characters -- this file's style is one field per line; \
                 split a multi-field line so every field is individually \
                 visible to this allowlist: {trimmed}"
            );

            let (name, ty) = content
                .split_once(':')
                .expect("exactly one top-level ':' was just confirmed above");
            fields.push((
                name.trim().to_string(),
                ty.trim().trim_end_matches(',').trim().to_string(),
            ));
        }
        assert!(
            closed,
            "SessionEntry struct definition must be closed by a line that is \
             exactly `}}` -- if the struct moved or got indented, fix this \
             parser rather than weakening the assertion below"
        );

        // D3: name AND type are pinned -- retyping an existing field (e.g.
        // `token_paths: Vec<Vec<u32>>` -> `Vec<Vec<SomeHandle>>`) must fail
        // this test even though the field NAME didn't change.
        let expected: Vec<(&str, &str)> = vec![
            ("token_paths", "Vec<Vec<u32>>"),
            ("priority", "u32"),
            ("pin_ttl", "Option<Duration>"),
            ("last_touch", "Instant"),
            ("expires_at", "Instant"),
            ("pending_cleanup", "bool"),
        ];
        let actual: Vec<(&str, &str)> = fields
            .iter()
            .map(|(n, t)| (n.as_str(), t.as_str()))
            .collect();
        assert_eq!(
            actual, expected,
            "a new or retyped SessionEntry field must be justified against \
             D9 -- it may name token paths only, never a laiath-cache \
             resource handle."
        );
    }
}
