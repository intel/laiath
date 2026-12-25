// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Tokenize reuse table (prompt-reuse S1, plan.md C-TABLE).
//!
//! Host-memory table keyed by `session_id`: each session's last rendered chat
//! text + ids + word checkpoints. The next request of the same session (or of
//! the session named by `common_prefix_with`) copies ids up to the last safe
//! checkpoint inside the byte-LCP and encodes only the tail
//! (`Tokenizer::encode_incremental`). The result equals `Tokenizer::encode`
//! element-wise; a miss is a full encode. Independent of radix.

// The call site is in the sycl-only `driver`; non-sycl builds see no caller.
#![cfg_attr(not(feature = "sycl"), allow(dead_code))]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use laiath_model::tokenizer::{EncodeCheckpoint, Tokenizer};

/// Session keys read from the request extras (WP3 keys).
#[derive(Debug, Clone, Default)]
pub(crate) struct ReuseKeys {
    pub own_session: Option<String>,
    pub own_request: Option<String>,
    pub cpw_session: Option<String>,
    pub cpw_request: Option<String>,
    /// `engine.plan_id` (non-empty).
    pub plan_id: Option<String>,
    /// Priority-0 evict hint (`engine.hint_tier == "0"` with a plan id): the
    /// request itself is never stored.
    pub evict: bool,
}

impl ReuseKeys {
    pub(crate) fn from_extras(extras: &abi_stable::std_types::RVec<laiath_engine_abi::RKv>) -> Self {
        let get = |k: &str| {
            crate::state::extras_get_string(extras, k)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let plan_id = get("engine.plan_id");
        let evict = plan_id.is_some()
            && crate::state::extras_get_string(extras, "engine.hint_tier") == Some("0");
        Self {
            own_session: get("engine.lineage_session_id"),
            own_request: get("engine.lineage_request_id"),
            cpw_session: get("engine.cpw_session_id"),
            cpw_request: get("engine.cpw_request_id"),
            plan_id,
            evict,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReuseSource {
    Own,
    Cpw,
    Miss,
    Off,
}

impl ReuseSource {
    fn as_str(self) -> &'static str {
        match self {
            ReuseSource::Own => "own",
            ReuseSource::Cpw => "cpw",
            ReuseSource::Miss => "miss",
            ReuseSource::Off => "off",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ReuseOutcome {
    pub ids: Vec<u32>,
    pub reused_tokens: u32,
    pub source: ReuseSource,
    pub tokenize_us: u64,
}

/// Per-request tokenize values carried to every `RFeatureTrace` site.
#[derive(Clone, Copy, Default)]
pub(crate) struct TokenizeTrace {
    pub tokenize_us: u64,
    pub reused_tokens: u64,
    pub prompt_ids_hash: u64,
}

/// FNV-1a 64 over the little-endian bytes of the ids.
pub(crate) fn prompt_ids_hash(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// `LAIATH_PROMPT_IDS_HASH=1`, read once.
fn prompt_ids_hash_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_PROMPT_IDS_HASH").map(|v| v == "1").unwrap_or(false))
}

impl TokenizeTrace {
    pub(crate) fn from_outcome(o: &ReuseOutcome) -> Self {
        TokenizeTrace {
            tokenize_us: o.tokenize_us,
            reused_tokens: o.reused_tokens as u64,
            prompt_ids_hash: if prompt_ids_hash_enabled() { prompt_ids_hash(&o.ids) } else { 0 },
        }
    }
}

/// Table configuration (env tunables, read once; passed as a struct in tests).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReuseCfg {
    pub enabled: bool,
    pub budget_bytes: usize,
    pub ttl: Duration,
}

impl ReuseCfg {
    fn from_env() -> Self {
        let enabled = std::env::var("LAIATH_TOKENIZE_REUSE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let budget_mb = std::env::var("LAIATH_TOKENIZE_REUSE_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256);
        let ttl_s = std::env::var("LAIATH_TOKENIZE_REUSE_TTL_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1800);
        Self {
            enabled,
            budget_bytes: budget_mb.saturating_mul(1024 * 1024),
            ttl: Duration::from_secs(ttl_s),
        }
    }
}

fn cfg() -> &'static ReuseCfg {
    static CELL: OnceLock<ReuseCfg> = OnceLock::new();
    CELL.get_or_init(ReuseCfg::from_env)
}

/// One stored session entry. Data is `Arc`'d so a lookup clones cheaply and
/// the table lock is not held during encode.
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    pub request_id: String,
    pub plan_id: Option<String>,
    pub rendered: Arc<String>,
    pub ids: Arc<Vec<u32>>,
    pub checkpoints: Arc<Vec<EncodeCheckpoint>>,
    pub tokenizer_fp: laiath_model::crypto::Fingerprint,
    pub bytes: usize,
    pub last_used: Instant,
}

/// `bytes = rendered.len() + 4*ids.len() + 12*checkpoints.len()`.
pub(crate) fn entry_bytes(rendered: &str, ids: usize, checkpoints: usize) -> usize {
    rendered.len() + 4 * ids + 12 * checkpoints
}

#[derive(Debug)]
pub(crate) enum Lookup {
    Off,
    Miss,
    Hit { source: ReuseSource, entry: Entry },
}

#[derive(Debug, Default)]
pub(crate) struct ReuseTable {
    map: HashMap<String, Entry>,
}

impl ReuseTable {
    fn expired(e: &Entry, cfg: &ReuseCfg, now: Instant) -> bool {
        now.saturating_duration_since(e.last_used) > cfg.ttl
    }

    /// Own-session entry, else cpw-session entry, else miss. A fingerprint
    /// mismatch or an expired entry is a miss. A hit refreshes `last_used`.
    pub(crate) fn lookup(&mut self, keys: &ReuseKeys, fp: &laiath_model::crypto::Fingerprint, cfg: &ReuseCfg, now: Instant) -> Lookup {
        if !cfg.enabled {
            return Lookup::Off;
        }
        let cands = [
            (keys.own_session.as_deref(), ReuseSource::Own),
            (keys.cpw_session.as_deref(), ReuseSource::Cpw),
        ];
        for (key, source) in cands {
            let Some(key) = key else { continue };
            let Some(e) = self.map.get_mut(key) else { continue };
            if Self::expired(e, cfg, now) || e.tokenizer_fp != *fp {
                continue;
            }
            e.last_used = now;
            return Lookup::Hit { source, entry: e.clone() };
        }
        Lookup::Miss
    }

    /// Store under `key` (own session only; caller guarantees). Drops expired
    /// entries, then LRU until `sum(bytes) + new <= budget`; an entry larger
    /// than the budget is not stored.
    pub(crate) fn upsert(&mut self, key: &str, mut entry: Entry, cfg: &ReuseCfg, now: Instant) {
        if !cfg.enabled {
            return;
        }
        if let Some(old) = self.map.remove(key) {
            if entry.plan_id.is_none() {
                entry.plan_id = old.plan_id;
            }
        }
        self.map.retain(|_, e| !Self::expired(e, cfg, now));
        if entry.bytes > cfg.budget_bytes {
            return;
        }
        let mut sum: usize = self.map.values().map(|e| e.bytes).sum();
        while sum + entry.bytes > cfg.budget_bytes {
            let Some(victim) = self
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(e) = self.map.remove(&victim) {
                sum -= e.bytes;
            }
        }
        entry.last_used = now;
        self.map.insert(key.to_owned(), entry);
    }

    /// Drops every entry recorded with `plan_id` and the entry keyed by
    /// `own_session`. Returns (entries dropped, bytes dropped).
    pub(crate) fn release(&mut self, plan_id: &str, own_session: Option<&str>) -> (usize, usize) {
        let (mut n, mut b) = (0usize, 0usize);
        self.map.retain(|k, e| {
            let hit = e.plan_id.as_deref() == Some(plan_id) || Some(k.as_str()) == own_session;
            if hit {
                n += 1;
                b += e.bytes;
            }
            !hit
        });
        (n, b)
    }

    #[cfg(test)]
    fn total_bytes(&self) -> usize {
        self.map.values().map(|e| e.bytes).sum()
    }
}

fn global_table() -> &'static Mutex<ReuseTable> {
    static CELL: OnceLock<Mutex<ReuseTable>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(ReuseTable::default()))
}

/// Rendered chat text -> token ids, reusing the session's previous encode when
/// possible. Equals `tok.encode(rendered)` element-wise.
pub(crate) fn encode_rendered(tok: &Tokenizer, rendered: &str, keys: &ReuseKeys) -> ReuseOutcome {
    encode_rendered_with(tok, rendered, keys, cfg(), global_table())
}

/// Priority-0 evict hint: drop the plan's entries and (Path A) the lineage
/// session's own entry. No-op (no lock, no log) for another tier or flag off.
pub(crate) fn release_for_hint(plan_id: &str, tier: u8, own_session: Option<&str>) {
    release_with(plan_id, tier, own_session, cfg(), global_table())
}

fn release_with(
    plan_id: &str,
    tier: u8,
    own_session: Option<&str>,
    cfg: &ReuseCfg,
    table: &Mutex<ReuseTable>,
) {
    if tier != 0 || !cfg.enabled {
        return;
    }
    let (n, b) = table
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release(plan_id, own_session);
    // Logged after the lock is released.
    tracing::info!(
        "tokenize_reuse release plan_id={} by_session={} dropped={} bytes={}",
        plan_id,
        if own_session.is_some() { "yes" } else { "no" },
        n,
        b,
    );
}

/// Store rule: the table key a request is stored under, if any. Never for an
/// evict request, a bypassed (Off) request, or a request without lineage.
fn store_key(keys: &ReuseKeys, source: ReuseSource) -> Option<&str> {
    if source == ReuseSource::Off || keys.evict {
        return None;
    }
    keys.own_session.as_deref()
}

#[cfg(test)]
pub(crate) fn test_global_enabled() -> bool {
    cfg().enabled
}

#[cfg(test)]
pub(crate) fn test_global_insert(key: &str, plan_id: &str) {
    let e = Entry {
        request_id: String::new(),
        plan_id: Some(plan_id.to_owned()),
        rendered: Arc::new(String::new()),
        ids: Arc::new(Vec::new()),
        checkpoints: Arc::new(Vec::new()),
        tokenizer_fp: [0u8; laiath_model::crypto::FINGERPRINT_LEN],
        bytes: 1,
        last_used: Instant::now(),
    };
    global_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .upsert(key, e, cfg(), Instant::now());
}

#[cfg(test)]
pub(crate) fn test_global_has(key: &str) -> bool {
    global_table().lock().unwrap_or_else(|e| e.into_inner()).map.contains_key(key)
}

fn encode_rendered_with(
    tok: &Tokenizer,
    rendered: &str,
    keys: &ReuseKeys,
    cfg: &ReuseCfg,
    table: &Mutex<ReuseTable>,
) -> ReuseOutcome {
    let started = Instant::now();
    let fp = tok.reuse_fingerprint();

    // Lock only for the lookup; encode runs without it.
    let lookup = table
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .lookup(keys, &fp, cfg, started);

    let (ids, cps, reused, source) = match lookup {
        Lookup::Off => (tok.encode(rendered), Vec::new(), 0u32, ReuseSource::Off),
        Lookup::Hit { source, entry } => {
            let inc = tok.encode_incremental(&entry.rendered, &entry.ids, &entry.checkpoints, rendered);
            (inc.ids, inc.checkpoints, inc.reused_tokens, source)
        }
        Lookup::Miss => {
            let (ids, cps) = tok.encode_with_checkpoints(rendered);
            (ids, cps, 0u32, ReuseSource::Miss)
        }
    };

    // Upsert under the own session only; a request without lineage, and an
    // evict request, is not stored.
    {
        if let Some(own) = store_key(keys, source) {
            let bytes = entry_bytes(rendered, ids.len(), cps.len());
            let entry = Entry {
                request_id: keys.own_request.clone().unwrap_or_default(),
                plan_id: keys.plan_id.clone(),
                rendered: Arc::new(rendered.to_owned()),
                ids: Arc::new(ids.clone()),
                checkpoints: Arc::new(cps),
                tokenizer_fp: fp,
                bytes,
                last_used: started,
            };
            table
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .upsert(own, entry, cfg, Instant::now());
        }
    }

    let tokenize_us = started.elapsed().as_micros() as u64;
    // Logged after the lock is released (DA-28).
    tracing::info!(
        "tokenize_reuse source={} reused={} ids={} cpw_hint={}",
        source.as_str(),
        reused,
        ids.len(),
        if keys.cpw_session.is_some() { "yes" } else { "no" },
    );
    ReuseOutcome { ids, reused_tokens: reused, source, tokenize_us }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FP: laiath_model::crypto::Fingerprint = [7u8; laiath_model::crypto::FINGERPRINT_LEN];

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prompt_ids_hash_fnv1a_le() {
        assert_eq!(prompt_ids_hash(&[]), 0xcbf29ce484222325);
        let mut h: u64 = 0xcbf29ce484222325;
        for b in [1u8, 0, 0, 0] {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        assert_eq!(prompt_ids_hash(&[1u32]), h);
        assert_ne!(prompt_ids_hash(&[1, 2]), prompt_ids_hash(&[2, 1]));
    }

    fn cfg_on(budget: usize, ttl_s: u64) -> ReuseCfg {
        ReuseCfg { enabled: true, budget_bytes: budget, ttl: Duration::from_secs(ttl_s) }
    }

    fn entry(req: &str, rendered: &str, n_ids: usize, fp: laiath_model::crypto::Fingerprint, at: Instant) -> Entry {
        let ids = vec![1u32; n_ids];
        let cps = vec![EncodeCheckpoint { byte_off: 1, tok_idx: 1, t: 1 }; 2];
        Entry {
            request_id: req.to_owned(),
            plan_id: None,
            bytes: entry_bytes(rendered, ids.len(), cps.len()),
            rendered: Arc::new(rendered.to_owned()),
            ids: Arc::new(ids),
            checkpoints: Arc::new(cps),
            tokenizer_fp: fp,
            last_used: at,
        }
    }

    fn keys(own: Option<&str>, cpw: Option<&str>) -> ReuseKeys {
        ReuseKeys {
            own_session: own.map(str::to_owned),
            own_request: None,
            cpw_session: cpw.map(str::to_owned),
            cpw_request: None,
            ..Default::default()
        }
    }

    fn entry_p(req: &str, plan: Option<&str>, at: Instant) -> Entry {
        Entry { plan_id: plan.map(str::to_owned), ..entry(req, "0123456789", 10, FP, at) }
    }

    fn extras(pairs: &[(&str, &str)]) -> abi_stable::std_types::RVec<laiath_engine_abi::RKv> {
        use abi_stable::std_types::RString;
        use laiath_engine_abi::{RKv, RKvVariantVariant};
        pairs
            .iter()
            .map(|(k, v)| RKv {
                key: RString::from(*k),
                value: abi_stable::nonexhaustive_enum::NonExhaustive::new(RKvVariantVariant::String(
                    RString::from(*v),
                )),
            })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_matrix() {
        let now = Instant::now();
        let cfg = cfg_on(1 << 20, 100);
        let mut t = ReuseTable::default();
        t.upsert("s1", entry_p("r1", Some("P1"), now), &cfg, now);
        t.upsert("s2", entry_p("r2", Some("P2"), now), &cfg, now);
        t.upsert("s3", entry_p("r3", None, now), &cfg, now);
        let sz = entry_p("r", None, now).bytes;
        assert_eq!(t.total_bytes(), 3 * sz);
        assert_eq!(t.release("P1", None), (1, sz));
        assert_eq!(t.total_bytes(), 2 * sz);
        assert!(matches!(t.lookup(&keys(Some("s1"), None), &FP, &cfg, now), Lookup::Miss));
        assert!(matches!(t.lookup(&keys(Some("s2"), None), &FP, &cfg, now), Lookup::Hit { .. }));
        assert_eq!(t.release("P9", Some("s3")), (1, sz));
        assert!(matches!(t.lookup(&keys(Some("s3"), None), &FP, &cfg, now), Lookup::Miss));
        assert_eq!(t.release("P9", None), (0, 0));
        assert_eq!(t.total_bytes(), sz);
        assert!(matches!(t.lookup(&keys(Some("s2"), None), &FP, &cfg, now), Lookup::Hit { .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plan_id_carry_over() {
        let now = Instant::now();
        let cfg = cfg_on(1 << 20, 100);
        let mut t = ReuseTable::default();
        t.upsert("s1", entry_p("r1", Some("P1"), now), &cfg, now);
        t.upsert("s1", entry_p("r2", None, now), &cfg, now);
        assert_eq!(t.map["s1"].plan_id.as_deref(), Some("P1"));
        t.upsert("s1", entry_p("r3", Some("P2"), now), &cfg, now);
        assert_eq!(t.map["s1"].plan_id.as_deref(), Some("P2"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evict_request_not_stored() {
        let mut k = keys(Some("own"), None);
        assert_eq!(store_key(&k, ReuseSource::Miss), Some("own"));
        assert_eq!(store_key(&k, ReuseSource::Own), Some("own"));
        assert_eq!(store_key(&k, ReuseSource::Off), None);
        assert_eq!(store_key(&keys(None, None), ReuseSource::Miss), None);
        k.evict = true;
        assert_eq!(store_key(&k, ReuseSource::Miss), None);
        assert_eq!(store_key(&k, ReuseSource::Own), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_extras_plan_evict() {
        let k = ReuseKeys::from_extras(&extras(&[("engine.plan_id", "P1"), ("engine.hint_tier", "0")]));
        assert_eq!((k.plan_id.as_deref(), k.evict), (Some("P1"), true));
        let k = ReuseKeys::from_extras(&extras(&[("engine.plan_id", "P1"), ("engine.hint_tier", "2")]));
        assert_eq!((k.plan_id.as_deref(), k.evict), (Some("P1"), false));
        let k = ReuseKeys::from_extras(&extras(&[("engine.hint_tier", "0")]));
        assert_eq!((k.plan_id, k.evict), (None, false));
        let k = ReuseKeys::from_extras(&extras(&[("engine.plan_id", ""), ("engine.hint_tier", "0")]));
        assert_eq!((k.plan_id, k.evict), (None, false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_off_noop() {
        let now = Instant::now();
        let on = cfg_on(1 << 20, 100);
        let off = ReuseCfg { enabled: false, ..on };
        let table = Mutex::new(ReuseTable::default());
        {
            let mut t = table.lock().unwrap();
            t.upsert("s1", entry_p("r1", Some("P1"), now), &on, now);
            t.upsert("s2", entry_p("r2", None, now), &on, now);
        }
        let before = table.lock().unwrap().total_bytes();
        release_with("P1", 0, Some("s2"), &off, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), before, "flag off: unchanged");
        release_with("P1", 2, Some("s2"), &on, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), before, "tier 2: unchanged");
        release_with("P1", 0, Some("s2"), &on, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), 0, "tier 0 on: both dropped");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lookup_order_own_then_cpw() {
        let now = Instant::now();
        let cfg = cfg_on(1 << 20, 100);
        let mut t = ReuseTable::default();
        t.upsert("own", entry("r-own", "own text", 4, FP, now), &cfg, now);
        t.upsert("cpw", entry("r-cpw", "cpw text", 4, FP, now), &cfg, now);
        match t.lookup(&keys(Some("own"), Some("cpw")), &FP, &cfg, now) {
            Lookup::Hit { source: ReuseSource::Own, entry } => assert_eq!(entry.request_id, "r-own"),
            other => panic!("expected own hit, got {other:?}"),
        }
        match t.lookup(&keys(Some("absent"), Some("cpw")), &FP, &cfg, now) {
            Lookup::Hit { source: ReuseSource::Cpw, entry } => assert_eq!(entry.request_id, "r-cpw"),
            other => panic!("expected cpw hit, got {other:?}"),
        }
        assert!(matches!(
            t.lookup(&keys(Some("absent"), Some("absent2")), &FP, &cfg, now),
            Lookup::Miss
        ));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fp_mismatch_is_miss() {
        let now = Instant::now();
        let cfg = cfg_on(1 << 20, 100);
        let mut t = ReuseTable::default();
        t.upsert("own", entry("r", "text", 4, FP, now), &cfg, now);
        let other_fp = [8u8; laiath_model::crypto::FINGERPRINT_LEN];
        assert!(matches!(t.lookup(&keys(Some("own"), None), &other_fp, &cfg, now), Lookup::Miss));
        assert!(matches!(
            t.lookup(&keys(Some("own"), None), &FP, &cfg, now),
            Lookup::Hit { .. }
        ));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn missing_session_full_encode() {
        let now = Instant::now();
        let cfg = cfg_on(1 << 20, 100);
        let mut t = ReuseTable::default();
        t.upsert("own", entry("r", "text", 4, FP, now), &cfg, now);
        // No lineage and no hint: nothing is looked up -> Miss (full encode).
        assert!(matches!(t.lookup(&keys(None, None), &FP, &cfg, now), Lookup::Miss));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn byte_budget_lru_evicts() {
        let t0 = Instant::now();
        let one = entry("r", "0123456789", 10, FP, t0);
        let sz = one.bytes;
        assert_eq!(sz, 10 + 4 * 10 + 12 * 2);
        let cfg = cfg_on(sz * 2 + sz / 2, 1000); // holds 2 entries, not 3
        let mut t = ReuseTable::default();
        t.upsert("a", entry("ra", "0123456789", 10, FP, t0), &cfg, t0);
        assert_eq!(t.total_bytes(), sz);
        let t1 = t0 + Duration::from_secs(1);
        t.upsert("b", entry("rb", "0123456789", 10, FP, t1), &cfg, t1);
        assert_eq!(t.total_bytes(), 2 * sz);
        // Touch "a" so "b" is the LRU victim.
        let t2 = t0 + Duration::from_secs(2);
        assert!(matches!(t.lookup(&keys(Some("a"), None), &FP, &cfg, t2), Lookup::Hit { .. }));
        let t3 = t0 + Duration::from_secs(3);
        t.upsert("c", entry("rc", "0123456789", 10, FP, t3), &cfg, t3);
        assert_eq!(t.total_bytes(), 2 * sz);
        assert!(t.total_bytes() <= cfg.budget_bytes);
        assert!(matches!(t.lookup(&keys(Some("b"), None), &FP, &cfg, t3), Lookup::Miss));
        assert!(matches!(t.lookup(&keys(Some("a"), None), &FP, &cfg, t3), Lookup::Hit { .. }));
        assert!(matches!(t.lookup(&keys(Some("c"), None), &FP, &cfg, t3), Lookup::Hit { .. }));
        // An entry larger than the budget is not stored and sum stays bounded.
        let big = entry("rbig", &"x".repeat(cfg.budget_bytes), 10, FP, t3);
        assert!(big.bytes > cfg.budget_bytes);
        t.upsert("big", big, &cfg, t3);
        assert!(matches!(t.lookup(&keys(Some("big"), None), &FP, &cfg, t3), Lookup::Miss));
        assert!(t.total_bytes() <= cfg.budget_bytes);
        // Replace-in-place charges once.
        let t4 = t0 + Duration::from_secs(4);
        t.upsert("a", entry("ra2", "0123456789", 10, FP, t4), &cfg, t4);
        t.upsert("a", entry("ra3", "0123456789", 10, FP, t4), &cfg, t4);
        assert_eq!(t.total_bytes(), 2 * sz); // "a" + "c" (still within ttl)
        // Every entry past TTL: one new upsert leaves only that entry's bytes.
        let t5 = t0 + Duration::from_secs(5000);
        let d = entry("rd", "0123456789", 10, FP, t5);
        let dsz = d.bytes;
        t.upsert("d", d, &cfg, t5);
        assert_eq!(t.total_bytes(), dsz);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ttl_expires() {
        let now = Instant::now();
        let cfg = cfg_on(1 << 20, 1);
        let mut t = ReuseTable::default();
        t.upsert("own", entry("r", "text", 4, FP, now), &cfg, now);
        assert!(matches!(
            t.lookup(&keys(Some("own"), None), &FP, &cfg, now),
            Lookup::Hit { .. }
        ));
        let later = now + Duration::from_secs(2);
        assert!(matches!(t.lookup(&keys(Some("own"), None), &FP, &cfg, later), Lookup::Miss));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn switch_off_never_reuses() {
        let now = Instant::now();
        let on = cfg_on(1 << 20, 100);
        let off = ReuseCfg { enabled: false, ..on };
        let mut t = ReuseTable::default();
        t.upsert("own", entry("r", "text", 4, FP, now), &off, now);
        assert_eq!(t.total_bytes(), 0, "nothing stored when off");
        t.upsert("own", entry("r", "text", 4, FP, now), &on, now);
        assert!(matches!(t.lookup(&keys(Some("own"), None), &FP, &off, now), Lookup::Off));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_rendered_equals_full_encode() {
        let path = std::env::var("LAIATH_TEST_GGUF").unwrap_or_default();
        if path.is_empty() || !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF to override)");
            return;
        }
        let gguf = laiath_model::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
        let sys = "<|im_start|>system\nYou are a helpful assistant. Be concise.<|im_end|>\n";
        let t1 = format!("{sys}<|im_start|>user\nHello there, how are you today?<|im_end|>\n<|im_start|>assistant\n");
        let t2 = format!(
            "{sys}<|im_start|>user\nHello there, how are you today?<|im_end|>\n<|im_start|>assistant\nFine.<|im_end|>\n<|im_start|>user\nTell me about tokenizers.<|im_end|>\n<|im_start|>assistant\n"
        );
        let table = Mutex::new(ReuseTable::default());
        let cfg = cfg_on(64 << 20, 100);
        let k = ReuseKeys {
            own_session: Some("s-test".to_owned()),
            own_request: Some("r".to_owned()),
            cpw_session: None,
            cpw_request: None,
            ..Default::default()
        };
        let o1 = encode_rendered_with(&tok, &t1, &k, &cfg, &table);
        assert_eq!(o1.source, ReuseSource::Miss);
        assert_eq!(o1.ids, tok.encode(&t1));
        let o2 = encode_rendered_with(&tok, &t2, &k, &cfg, &table);
        assert_eq!(o2.source, ReuseSource::Own);
        assert!(o2.reused_tokens > 0, "own hit must reuse a prefix");
        assert_eq!(o2.ids, tok.encode(&t2));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    const WP25A_VARS: [&str; 3] = [
        "LAIATH_TOKENIZE_REUSE",
        "LAIATH_TOKENIZE_REUSE_BUDGET_MB",
        "LAIATH_TOKENIZE_REUSE_TTL_S",
    ];

    /// Sets the three vars (None = unset), runs `f`, restores the previous values.
    fn wp25a_with_env<R>(vals: [Option<&str>; 3], f: impl FnOnce() -> R) -> R {
        let saved: Vec<Option<String>> = WP25A_VARS.iter().map(|k| std::env::var(k).ok()).collect();
        for (k, v) in WP25A_VARS.iter().zip(vals) {
            match v {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        let r = f();
        for (k, v) in WP25A_VARS.iter().zip(saved) {
            match v {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        r
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25a_reuse_cfg_from_env_parses_values() {
        let c = wp25a_with_env([Some(" 0 "), Some(" 3 "), Some(" 7 ")], ReuseCfg::from_env);
        assert!(!c.enabled);
        assert_eq!(c.budget_bytes, 3 * 1024 * 1024);
        assert_eq!(c.ttl, Duration::from_secs(7));
        // Unparsable values fall back to the defaults (256 MiB, 1800 s); "1" stays enabled.
        let c = wp25a_with_env([Some("1"), Some("abc"), Some("-1")], ReuseCfg::from_env);
        assert!(c.enabled);
        assert_eq!(c.budget_bytes, 256 * 1024 * 1024);
        assert_eq!(c.ttl, Duration::from_secs(1800));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25a_release_with_recovers_poisoned_table() {
        let cfg = ReuseCfg { enabled: true, budget_bytes: 1 << 20, ttl: Duration::from_secs(100) };
        let table = Mutex::new(ReuseTable::default());
        let e = Entry {
            request_id: "r".to_owned(),
            plan_id: Some("P1".to_owned()),
            rendered: Arc::new(String::new()),
            ids: Arc::new(Vec::new()),
            checkpoints: Arc::new(Vec::new()),
            tokenizer_fp: [0u8; 32],
            bytes: 1,
            last_used: Instant::now(),
        };
        table.lock().unwrap().upsert("s1", e, &cfg, Instant::now());
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = table.lock().unwrap();
            panic!("wp25a: deliberate poison");
        }));
        assert!(table.is_poisoned());
        release_with("P1", 0, None, &cfg, &table);
        assert_eq!(table.lock().unwrap_or_else(|e| e.into_inner()).total_bytes(), 0);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    fn wp28o_entry(plan: Option<&str>, bytes: usize) -> Entry {
        Entry {
            request_id: "r".to_owned(),
            plan_id: plan.map(str::to_owned),
            rendered: Arc::new(String::new()),
            ids: Arc::new(Vec::new()),
            checkpoints: Arc::new(Vec::new()),
            tokenizer_fp: [0u8; 32],
            bytes,
            last_used: Instant::now(),
        }
    }

    fn wp28o_cfg(enabled: bool) -> ReuseCfg {
        ReuseCfg { enabled, budget_bytes: 1 << 20, ttl: Duration::from_secs(100) }
    }

    fn wp28o_plan_of(t: &ReuseTable, key: &str) -> Option<String> {
        t.map.get(key).and_then(|e| e.plan_id.clone())
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28o_reuse_source_as_str_all_arms() {
        assert_eq!(ReuseSource::Own.as_str(), "own");
        assert_eq!(ReuseSource::Cpw.as_str(), "cpw");
        assert_eq!(ReuseSource::Miss.as_str(), "miss");
        assert_eq!(ReuseSource::Off.as_str(), "off");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28o_upsert_plan_id_inheritance_arms() {
        let cfg = wp28o_cfg(true);
        let now = Instant::now();
        let mut t = ReuseTable::default();
        t.upsert("s", wp28o_entry(Some("OLD"), 1), &cfg, now);
        // A replacement without a plan id inherits the old one.
        t.upsert("s", wp28o_entry(None, 1), &cfg, now);
        assert_eq!(wp28o_plan_of(&t, "s").as_deref(), Some("OLD"));
        // A replacement with its own plan id keeps it.
        t.upsert("s", wp28o_entry(Some("NEW"), 1), &cfg, now);
        assert_eq!(wp28o_plan_of(&t, "s").as_deref(), Some("NEW"));
        // First insert of a key with no plan id and no predecessor stays None.
        t.upsert("fresh", wp28o_entry(None, 1), &cfg, now);
        assert_eq!(wp28o_plan_of(&t, "fresh"), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28o_release_with_gate_and_session_arms() {
        let on = wp28o_cfg(true);
        let off = wp28o_cfg(false);
        let table = Mutex::new(ReuseTable::default());
        let now = Instant::now();
        table.lock().unwrap().upsert("s1", wp28o_entry(Some("P1"), 5), &on, now);
        // Non-zero tier: no-op.
        release_with("P1", 1, None, &on, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), 5);
        // Disabled config: no-op.
        release_with("P1", 0, None, &off, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), 5);
        // Tier 0 with the own session named drops the entry keyed by it, even
        // when the plan id does not match.
        release_with("OTHER", 0, Some("s1"), &on, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), 0);
        // Tier 0 without a session and no match drops nothing.
        table.lock().unwrap().upsert("s2", wp28o_entry(Some("P2"), 7), &on, now);
        release_with("NOPE", 0, None, &on, &table);
        assert_eq!(table.lock().unwrap().total_bytes(), 7);
    }

    // RESIDUE tokenize_reuse.rs encode_rendered_with@342 needs a Tokenizer loaded from a real GGUF (no synthetic constructor)
    // RESIDUE tokenize_reuse.rs {closure}@355 poisoned-lock arm of encode_rendered_with, same Tokenizer-from-GGUF need
    // RESIDUE tokenize_reuse.rs {closure}@387 poisoned-lock arm of encode_rendered_with, same Tokenizer-from-GGUF need
}
