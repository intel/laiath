// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `plan_id` -> placement-hint registry.
//!
//! Pure bookkeeping, in the same layering as `cache_session.rs`: this module
//! stores token paths only and never calls into the radix tree. The caller
//! applies / drops the radix references the outcomes describe.
//!
//! Tiers: 0 evict (entry removed), 1 retain, 2 waiting, 3 pin. p1/p2 entries
//! expire after `PLAN_IDLE_TTL` through mark-then-drain (so a path is released
//! at most once); p3 entries never expire.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Reported tier when a request carries no hint.
pub(crate) const HINT_TIER_NONE: u8 = 255;
/// Registry cap; a new plan beyond it is `CapFull`.
pub(crate) const MAX_PLANS: usize = 4096;
/// Idle expiry for p1/p2 entries (same value as `DEFAULT_SESSION_TTL`).
pub(crate) const PLAN_IDLE_TTL: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HintRequest {
    pub(crate) plan_id: String,
    pub(crate) tier: u8,
    /// 0 GLOBAL, 1 SESSION.
    pub(crate) scope: u8,
}

/// A bound token path with the radix hold it took: `(prefix len, hint_gen)` per
/// entry-bearing path node (plain data, no laiath_cache type).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BoundPath {
    pub(crate) tokens: Vec<u32>,
    pub(crate) hold: Vec<(usize, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AdmitOutcome {
    New,
    Same,
    Retier { old_tier: u8, paths: Vec<BoundPath> },
    /// `old_tier` is the removed entry's tier (`None`: no entry, or one already
    /// taken for expiry release); `paths` are its bound paths.
    Release { old_tier: Option<u8>, paths: Vec<BoundPath> },
    CapFull,
}

struct PlanEntry {
    tier: u8,
    token_paths: Vec<BoundPath>,
    last_touch: Instant,
    pending_cleanup: bool,
}

type Registry = Mutex<HashMap<String, PlanEntry>>;

fn registry() -> &'static Registry {
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock() -> std::sync::MutexGuard<'static, HashMap<String, PlanEntry>> {
    registry().lock().unwrap_or_else(|e| e.into_inner())
}

/// None when `plan_id` or `tier` is absent (the no-hint guard).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn hint_request(
    plan_id: Option<&str>,
    tier: Option<u8>,
    scope: u8,
) -> Option<HintRequest> {
    let plan_id = plan_id?;
    let tier = tier?;
    Some(HintRequest { plan_id: plan_id.to_string(), tier, scope })
}

pub(crate) fn admit(req: &HintRequest, now: Instant) -> AdmitOutcome {
    let mut reg = lock();
    // A marked entry already had its paths taken for release: start fresh.
    if reg.get(&req.plan_id).is_some_and(|e| e.pending_cleanup) {
        reg.remove(&req.plan_id);
    }
    if req.tier == 0 {
        return match reg.remove(&req.plan_id) {
            Some(e) => AdmitOutcome::Release { old_tier: Some(e.tier), paths: e.token_paths },
            None => AdmitOutcome::Release { old_tier: None, paths: Vec::new() },
        };
    }
    match reg.get_mut(&req.plan_id) {
        Some(e) => {
            e.last_touch = now;
            if e.tier == req.tier {
                AdmitOutcome::Same
            } else {
                let old_tier = e.tier;
                e.tier = req.tier;
                AdmitOutcome::Retier { old_tier, paths: e.token_paths.clone() }
            }
        }
        None => {
            if reg.len() >= MAX_PLANS {
                return AdmitOutcome::CapFull;
            }
            reg.insert(
                req.plan_id.clone(),
                PlanEntry {
                    tier: req.tier,
                    token_paths: Vec::new(),
                    last_touch: now,
                    pending_cleanup: false,
                },
            );
            AdmitOutcome::New
        }
    }
}

/// false = unknown plan (or marked for cleanup) or duplicate path.
pub(crate) fn record_path(
    plan_id: &str,
    path: &[u32],
    hold: Vec<(usize, u64)>,
    now: Instant,
) -> bool {
    let mut reg = lock();
    match reg.get_mut(plan_id) {
        Some(e) if !e.pending_cleanup => {
            e.last_touch = now;
            if e.token_paths.iter().any(|p| p.tokens.as_slice() == path) {
                false
            } else {
                e.token_paths.push(BoundPath { tokens: path.to_vec(), hold });
                true
            }
        }
        _ => false,
    }
}

/// Overwrites the hold of the record with these tokens; false if the plan
/// (live) or the record is gone.
pub(crate) fn replace_path(
    plan_id: &str,
    tokens: &[u32],
    hold: Vec<(usize, u64)>,
    now: Instant,
) -> bool {
    let mut reg = lock();
    match reg.get_mut(plan_id) {
        Some(e) if !e.pending_cleanup => match e
            .token_paths
            .iter_mut()
            .find(|p| p.tokens.as_slice() == tokens)
        {
            Some(p) => {
                p.hold = hold;
                e.last_touch = now;
                true
            }
            None => false,
        },
        _ => false,
    }
}

/// Replaces the bound paths of a live entry.
pub(crate) fn set_paths(plan_id: &str, paths: Vec<BoundPath>) {
    if let Some(e) = lock().get_mut(plan_id) {
        if !e.pending_cleanup {
            e.token_paths = paths;
        }
    }
}

pub(crate) fn set_tier(plan_id: &str, tier: u8) {
    if let Some(e) = lock().get_mut(plan_id) {
        e.tier = tier;
    }
}

/// `(tier, paths)` of a live (not marked) entry.
pub(crate) fn lookup(plan_id: &str) -> Option<(u8, Vec<BoundPath>)> {
    let reg = lock();
    reg.get(plan_id)
        .filter(|e| !e.pending_cleanup)
        .map(|e| (e.tier, e.token_paths.clone()))
}

/// Marks idle p1/p2 entries and takes their paths (the mark stays until
/// `finalize_expired`). Already-marked entries are not returned again.
pub(crate) fn pending_expired(now: Instant) -> Vec<(String, u8, Vec<BoundPath>)> {
    let mut reg = lock();
    let mut out = Vec::new();
    for (id, e) in reg.iter_mut() {
        if e.pending_cleanup || e.tier == 3 {
            continue;
        }
        if now.saturating_duration_since(e.last_touch) >= PLAN_IDLE_TTL {
            e.pending_cleanup = true;
            out.push((id.clone(), e.tier, std::mem::take(&mut e.token_paths)));
        }
    }
    out
}

/// Removes a marked entry after its paths were released.
pub(crate) fn finalize_expired(plan_id: &str) -> bool {
    let mut reg = lock();
    if reg.get(plan_id).is_some_and(|e| e.pending_cleanup) {
        reg.remove(plan_id);
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Pending hints: the latest hint seen for a plan that is not registered yet.
//
// Both the request (written at engine entry, before it is queued to the
// driver) and an amend that finds no registered plan write here; the last
// write wins, which is API arrival order. `handle_open` takes the entry and
// uses it instead of the request's own hint, so an amend that overtook the
// queued request is not lost. The entry is consumed on read. There is no
// time limit (a request can wait long); the table is bounded by
// `MAX_PENDING`, and a write into a full table evicts the oldest entry.

/// Pending-table cap.
pub(crate) const MAX_PENDING: usize = 4096;

struct PendingHint {
    tier: u8,
    scope: u8,
    seq: u64,
}

#[derive(Default)]
struct PendingTable {
    map: HashMap<String, PendingHint>,
    /// Write order, oldest first. Holds stale items (taken, undone or
    /// overwritten entries); an item is live only if the map entry has the
    /// same `seq`. Compacted when it outgrows twice the cap.
    order: std::collections::VecDeque<(String, u64)>,
    next_seq: u64,
}

fn pending_table() -> &'static Mutex<PendingTable> {
    static T: OnceLock<Mutex<PendingTable>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(PendingTable::default()))
}

fn pending_lock() -> std::sync::MutexGuard<'static, PendingTable> {
    pending_table().lock().unwrap_or_else(|e| e.into_inner())
}

/// Records `req` as the latest hint of its plan (overwrites an earlier one;
/// a full table evicts its oldest entry first). Returns a token for
/// `pending_undo`.
pub(crate) fn pending_write(req: &HintRequest) -> u64 {
    let mut t = pending_lock();
    if t.map.len() >= MAX_PENDING && !t.map.contains_key(&req.plan_id) {
        while let Some((id, seq)) = t.order.pop_front() {
            if t.map.get(&id).is_some_and(|e| e.seq == seq) {
                t.map.remove(&id);
                break;
            }
        }
    }
    if t.order.len() >= 2 * MAX_PENDING {
        let PendingTable { map, order, .. } = &mut *t;
        order.retain(|(id, seq)| map.get(id).is_some_and(|e| e.seq == *seq));
    }
    let seq = t.next_seq;
    t.next_seq += 1;
    t.map.insert(
        req.plan_id.clone(),
        PendingHint { tier: req.tier, scope: req.scope, seq },
    );
    t.order.push_back((req.plan_id.clone(), seq));
    seq
}

/// Removes the entry only if it is still the write `token` returned (a later
/// write by another request or an amend stays).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn pending_undo(plan_id: &str, token: u64) {
    let mut t = pending_lock();
    if t.map.get(plan_id).is_some_and(|e| e.seq == token) {
        t.map.remove(plan_id);
    }
}

/// Overwrites an existing pending entry with `req` (an amend applied to a
/// registered plan must also win over a queued request's older declare).
pub(crate) fn pending_update_if_present(req: &HintRequest) {
    if let Some(e) = pending_lock().map.get_mut(&req.plan_id) {
        e.tier = req.tier;
        e.scope = req.scope;
    }
}

/// Takes the latest pending hint of `plan_id`: `(tier, scope)`.
pub(crate) fn pending_take(plan_id: &str) -> Option<(u8, u8)> {
    pending_lock().map.remove(plan_id).map(|e| (e.tier, e.scope))
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    lock().clear();
    *pending_lock() = PendingTable::default();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache_session::tests::drain_guard;

    fn req(id: &str, tier: u8) -> HintRequest {
        HintRequest { plan_id: id.to_string(), tier, scope: 1 }
    }

    fn bp(tokens: &[u32], hold: &[(usize, u64)]) -> BoundPath {
        BoundPath { tokens: tokens.to_vec(), hold: hold.to_vec() }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_plan_id_is_noop() {
        let _g = drain_guard();
        reset_for_test();
        assert!(hint_request(None, Some(3), 1).is_none());
        assert!(hint_request(Some("p"), None, 1).is_none());
        assert!(lock().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plan_registry_rows() {
        let _g = drain_guard();
        reset_for_test();
        let t0 = Instant::now();
        assert_eq!(admit(&req("a", 2), t0), AdmitOutcome::New);
        assert_eq!(admit(&req("a", 2), t0), AdmitOutcome::Same);
        assert!(record_path("a", &[1, 2, 3], vec![(1, 5)], t0));
        assert!(!record_path("a", &[1, 2, 3], Vec::new(), t0), "duplicate path refused");
        assert!(!record_path("nope", &[1], Vec::new(), t0), "unknown plan refused");
        assert_eq!(
            admit(&req("a", 3), t0),
            AdmitOutcome::Retier { old_tier: 2, paths: vec![bp(&[1, 2, 3], &[(1, 5)])] }
        );
        set_tier("a", 2);
        assert_eq!(lookup("a"), Some((2, vec![bp(&[1, 2, 3], &[(1, 5)])])));
        assert!(replace_path("a", &[1, 2, 3], vec![(1, 9)], t0));
        assert!(!replace_path("a", &[7], Vec::new(), t0));
        assert_eq!(lookup("a"), Some((2, vec![bp(&[1, 2, 3], &[(1, 9)])])));
        set_paths("a", vec![bp(&[1, 2, 3], &[(1, 5)])]);
        assert_eq!(
            admit(&req("a", 0), t0),
            AdmitOutcome::Release { old_tier: Some(2), paths: vec![bp(&[1, 2, 3], &[(1, 5)])] }
        );
        assert!(lookup("a").is_none());

        // Idle expiry: p2 drains once, p3 never.
        assert_eq!(admit(&req("w", 2), t0), AdmitOutcome::New);
        assert!(record_path("w", &[7], Vec::new(), t0));
        assert_eq!(admit(&req("pin", 3), t0), AdmitOutcome::New);
        assert!(record_path("pin", &[8], Vec::new(), t0));
        let late = t0 + PLAN_IDLE_TTL + Duration::from_secs(1);
        assert!(pending_expired(t0).is_empty());
        let got = pending_expired(late);
        assert_eq!(got, vec![("w".to_string(), 2, vec![bp(&[7], &[])])]);
        assert!(pending_expired(late).is_empty(), "released at most once");
        assert!(finalize_expired("w"));
        assert!(!finalize_expired("w"));
        assert!(lookup("pin").is_some());

        // Cap.
        reset_for_test();
        for i in 0..MAX_PLANS {
            assert_eq!(admit(&req(&format!("p{i}"), 1), t0), AdmitOutcome::New);
        }
        assert_eq!(admit(&req("extra", 1), t0), AdmitOutcome::CapFull);
        reset_for_test();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn admit_release_uses_registry_tier() {
        let _g = drain_guard();
        reset_for_test();
        let t0 = Instant::now();
        assert_eq!(admit(&req("r", 3), t0), AdmitOutcome::New);
        assert!(record_path("r", &[4, 5], Vec::new(), t0));
        assert_eq!(
            admit(&req("r", 0), t0),
            AdmitOutcome::Release { old_tier: Some(3), paths: vec![bp(&[4, 5], &[])] }
        );
        // No entry: nothing to release.
        assert_eq!(
            admit(&req("r", 0), t0),
            AdmitOutcome::Release { old_tier: None, paths: Vec::new() }
        );
        // An entry marked for expiry already had its paths taken.
        assert_eq!(admit(&req("m", 2), t0), AdmitOutcome::New);
        assert!(record_path("m", &[9], Vec::new(), t0));
        let late = t0 + PLAN_IDLE_TTL + Duration::from_secs(1);
        assert_eq!(pending_expired(late).len(), 1);
        assert_eq!(
            admit(&req("m", 0), late),
            AdmitOutcome::Release { old_tier: None, paths: Vec::new() }
        );
        reset_for_test();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn d9_layering_gate_plan_hints() {
        let src = include_str!("plan_hints.rs");
        let needles = [
            concat!("laiath", "_cache"),
            concat!("Block", "Id"),
            concat!("Gdn", "SlotId"),
            concat!("Disk", "Id"),
        ];
        for (lineno, line) in src.lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            for needle in needles {
                assert!(
                    !line.contains(needle),
                    "D9 violation: plan_hints.rs:{} names `{}` in code: {}",
                    lineno + 1,
                    needle,
                    line.trim()
                );
            }
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::cache_session::tests::drain_guard;

    fn poison_mutex<T: Send>(m: &'static Mutex<T>) {
        let h = std::thread::spawn(move || {
            let _g = m.lock().unwrap();
            panic!("wp25b deliberate poison");
        });
        assert!(h.join().is_err());
        assert!(m.is_poisoned());
    }

    /// Covers the poison-recovery closure in `lock()` (`unwrap_or_else(|e| e.into_inner())`).
    /// Oracle: same HintRequest/admit rows as `plan_registry_rows` in `mod tests`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25b_lock_recovers_from_poisoned_registry() {
        let _g = drain_guard();
        reset_for_test();
        poison_mutex(registry());
        let t0 = Instant::now();
        let r = HintRequest { plan_id: "wp25b-a".to_string(), tier: 2, scope: 1 };
        assert_eq!(admit(&r, t0), AdmitOutcome::New);
        assert_eq!(admit(&r, t0), AdmitOutcome::Same);
        registry().clear_poison();
        reset_for_test();
        assert!(lock().is_empty());
    }

    /// Covers the poison-recovery closure in `pending_lock()`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25b_pending_lock_recovers_from_poisoned_table() {
        let _g = drain_guard();
        reset_for_test();
        poison_mutex(pending_table());
        let r = HintRequest { plan_id: "wp25b-p".to_string(), tier: 3, scope: 0 };
        let tok = pending_write(&r);
        assert_eq!(pending_take("wp25b-p"), Some((3, 0)));
        assert!(pending_take("wp25b-p").is_none());
        let _ = tok;
        pending_table().clear_poison();
        reset_for_test();
        assert!(pending_lock().map.is_empty());
    }
}
