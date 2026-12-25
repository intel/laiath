// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Exact result cache for `POST /v1/decisions` (Value Case 2).
//!
//! The cache keeps the *final answer* of a request, keyed by everything that can change it. A hit
//! returns the stored answer without any engine job (no queue, no KV, no forward). That is different
//! from the radix prefix cache, which reuses intermediate computation and still runs the rest of the
//! model. Because a wrong hit is a wrong answer, a request is only cacheable when the caller opts in
//! with a `cache` object that names a tenant partition and at least one version tag, and the key
//! covers the model's content, its decision config, the AutoThink settings, the parsed request, the
//! tenant and the versions. Anything degraded or refused is never stored.
//!
//! Identical requests that arrive while one of them is still computing wait for it instead of computing
//! again (single-flight), so concurrent identical requests get the same answer. A waiter never owns
//! anything: if the computing request fails or is cancelled, the next waiter takes over.
//!
//! In memory only (lost on restart), bounded by entry count, total bytes and a per-entry TTL; the least
//! recently used entry goes first. Expiry is lazy.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

pub const DEFAULT_TTL_S: u64 = 300;
pub const MAX_TTL_S: u64 = 3600;
pub const MAX_ENTRIES: usize = 1024;
pub const MAX_BYTES: usize = 64 * 1024 * 1024;

pub const ENV_DEFAULT_TTL_S: &str = "LAIATH_DECISIONS_CACHE_DEFAULT_TTL_S";
pub const ENV_MAX_TTL_S: &str = "LAIATH_DECISIONS_CACHE_MAX_TTL_S";
pub const ENV_MAX_ENTRIES: &str = "LAIATH_DECISIONS_CACHE_MAX_ENTRIES";
pub const ENV_MAX_MB: &str = "LAIATH_DECISIONS_CACHE_MAX_MB";
/// `on` (default) or `off`: the switch for the whole exact result cache.
pub const ENV_ENABLED: &str = "LAIATH_DECISIONS_CACHE";

/// The cache's tunables. The defaults suit a small development machine; a deployment sets them with the
/// `LAIATH_DECISIONS_CACHE_*` environment variables (read once, at startup).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// When false no request is served from or stored in the cache; a request that asks for it is answered by the
    /// model and its receipt says `cache_disabled`.
    pub enabled: bool,
    /// TTL of a request that does not name one.
    pub default_ttl_s: u64,
    /// Longest TTL a request may ask for (more is a 400).
    pub max_ttl_s: u64,
    pub max_entries: usize,
    pub max_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { enabled: true, default_ttl_s: DEFAULT_TTL_S, max_ttl_s: MAX_TTL_S, max_entries: MAX_ENTRIES, max_bytes: MAX_BYTES }
    }
}

impl Limits {
    /// Defaults overridden by the environment through `get`. A value that is not a positive whole number, or a
    /// default TTL above the maximum, is an error naming the variable: a misspelt limit must not be ignored.
    pub fn from_env_with(get: &dyn Fn(&str) -> Option<String>) -> Result<Limits, String> {
        let mut l = Limits::default();
        let read = |name: &str| -> Result<Option<u64>, String> {
            match get(name) {
                None => Ok(None),
                Some(v) => match v.trim().parse::<u64>() {
                    Ok(n) if n > 0 => Ok(Some(n)),
                    _ => Err(format!("{name}={v:?} must be a positive whole number")),
                },
            }
        };
        if let Some(v) = get(ENV_ENABLED) {
            l.enabled = match v.trim().to_ascii_lowercase().as_str() {
                "on" => true,
                "off" => false,
                _ => return Err(format!("{ENV_ENABLED}={v:?} must be \"on\" or \"off\"")),
            };
        }
        if let Some(n) = read(ENV_DEFAULT_TTL_S)? {
            l.default_ttl_s = n;
        }
        if let Some(n) = read(ENV_MAX_TTL_S)? {
            l.max_ttl_s = n;
        }
        if let Some(n) = read(ENV_MAX_ENTRIES)? {
            l.max_entries = usize::try_from(n).map_err(|_| format!("{ENV_MAX_ENTRIES} is too large"))?;
        }
        if let Some(n) = read(ENV_MAX_MB)? {
            l.max_bytes = usize::try_from(n.saturating_mul(1024 * 1024)).map_err(|_| format!("{ENV_MAX_MB} is too large"))?;
        }
        if l.default_ttl_s > l.max_ttl_s {
            return Err(format!(
                "{ENV_DEFAULT_TTL_S} ({}) is above {ENV_MAX_TTL_S} ({})",
                l.default_ttl_s, l.max_ttl_s
            ));
        }
        Ok(l)
    }
}

/// The process-wide limits: the environment, read once. An invalid setting is logged loudly and the defaults are
/// used (the server keeps serving; the log line names the variable).
pub fn limits() -> &'static Limits {
    static LIMITS: OnceLock<Limits> = OnceLock::new();
    LIMITS.get_or_init(|| match Limits::from_env_with(&|n| std::env::var(n).ok()) {
        Ok(l) => {
            tracing::info!(
                "decisions_cache limits enabled={} default_ttl_s={} max_ttl_s={} max_entries={} max_bytes={}",
                l.enabled, l.default_ttl_s, l.max_ttl_s, l.max_entries, l.max_bytes
            );
            l
        }
        Err(e) => {
            // A switch that cannot be read fails closed: only an explicit "on" (or no setting) leaves the cache on.
            let enabled = std::env::var(ENV_ENABLED).map_or(true, |v| v.trim().eq_ignore_ascii_case("on"));
            tracing::error!("decisions_cache: {e}; using the default limits (cache enabled: {enabled})");
            Limits { enabled, ..Limits::default() }
        }
    })
}
/// Header carrying the tenant partition (an opaque digest set by MS1; the engine never sees the raw tenant key).
pub const TENANT_HEADER: &str = "x-laiath-tenant";

/// What a request asked for with its `cache` object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheSpec {
    pub ttl_s: u64,
    /// Version tags (name, value), sorted by name; never empty.
    pub versions: Vec<(String, String)>,
}

struct Entry {
    tenant: String,
    value: String,
    inserted: Instant,
    expires: Instant,
    used: u64,
}

#[derive(Default)]
struct Inner {
    map: HashMap<String, Entry>,
    bytes: usize,
    tick: u64,
}

/// Cumulative counters and current occupancy, for `/v1/metrics`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub stores: u64,
    /// Answers that were not stored: a refusal or degraded answer, or one bigger than the whole byte budget.
    pub skipped: u64,
    /// Entries pushed out by the entry or byte limit.
    pub evictions: u64,
    /// Entries dropped because their TTL ran out.
    pub expirations: u64,
    /// Entries removed by an explicit flush.
    pub flushed: u64,
    /// Requests that waited for an identical in-flight request instead of computing.
    pub coalesced: u64,
    /// Requests that did not use the cache (no `cache` object, or `scope: "none"`).
    pub bypass: u64,
    /// Questions and input tokens that the cache saved from the engine.
    pub avoided_questions: u64,
    pub avoided_input_tokens: u64,
    /// Bypasses by degradation reason: the request asked for the cache and did not get it.
    pub degraded_scope_unsupported: u64,
    pub degraded_cache_disabled: u64,
    pub degraded_versions_missing: u64,
    pub entries: u64,
    pub bytes: u64,
}

#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    stores: AtomicU64,
    skipped: AtomicU64,
    evictions: AtomicU64,
    expirations: AtomicU64,
    flushed: AtomicU64,
    coalesced: AtomicU64,
    bypass: AtomicU64,
    avoided_questions: AtomicU64,
    avoided_input_tokens: AtomicU64,
    degraded_scope_unsupported: AtomicU64,
    degraded_cache_disabled: AtomicU64,
    degraded_versions_missing: AtomicU64,
}

/// Upper bounds, in microseconds, of the latency histograms (a hit takes well under a millisecond, so the engine's
/// millisecond histogram type is too coarse).
const LATENCY_BOUNDS_US: [u64; 10] = [50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 50_000, 250_000];

/// A fixed-bucket latency histogram exposed in seconds.
#[derive(Default)]
pub struct LatencyHistogram {
    buckets: [AtomicU64; LATENCY_BOUNDS_US.len()],
    sum_us: AtomicU64,
    count: AtomicU64,
}

impl LatencyHistogram {
    pub fn observe(&self, d: Duration) {
        let us = u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
        if let Some(b) = self.buckets.get(LATENCY_BOUNDS_US.partition_point(|&b| b < us)) {
            b.fetch_add(1, Ordering::Relaxed);
        }
        self.sum_us.fetch_add(us, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// `(le_seconds, cumulative_count)` in ascending order, for Prometheus `_bucket{le=...}` lines.
    pub fn cumulative_seconds(&self) -> Vec<(f64, u64)> {
        let mut running = 0u64;
        LATENCY_BOUNDS_US
            .iter()
            .zip(&self.buckets)
            .map(|(&us, c)| {
                running += c.load(Ordering::Relaxed);
                (us as f64 / 1e6, running)
            })
            .collect()
    }

    pub fn sum_seconds(&self) -> f64 {
        self.sum_us.load(Ordering::Relaxed) as f64 / 1e6
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }
}

/// Keys that are being computed right now; the receiver resolves (with an error) when the owner is gone.
type Flights = Arc<Mutex<HashMap<String, tokio::sync::watch::Receiver<()>>>>;

/// Held by the request that computes a key. Dropping it (done, failed or cancelled) frees the key and wakes the waiters.
pub struct Flight {
    key: String,
    flights: Flights,
    _done: tokio::sync::watch::Sender<()>,
}

impl Drop for Flight {
    fn drop(&mut self) {
        self.flights.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
    }
}

pub enum Claim {
    /// This request computes the key.
    Owner(Flight),
    /// Another request is computing it; `changed()` returns when that request is over.
    Wait(tokio::sync::watch::Receiver<()>),
}

pub struct DecisionCache {
    inner: Mutex<Inner>,
    flights: Flights,
    lookup_latency: LatencyHistogram,
    hit_latency: LatencyHistogram,
    max_entries: usize,
    max_bytes: usize,
    counters: Counters,
}

impl Default for DecisionCache {
    fn default() -> Self {
        let l = limits();
        Self::with_limits(l.max_entries, l.max_bytes)
    }
}

impl DecisionCache {
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        DecisionCache {
            inner: Mutex::new(Inner::default()),
            flights: Flights::default(),
            lookup_latency: LatencyHistogram::default(),
            hit_latency: LatencyHistogram::default(),
            max_entries,
            max_bytes,
            counters: Counters::default(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The stored answer and its age in seconds, or `None` (absent or expired; an expired entry is dropped).
    /// Counts one hit or one miss.
    pub fn get(&self, key: &str, now: Instant) -> Option<(String, u64)> {
        let found = self.lookup(key, now).map(|(v, age, _)| (v, age));
        let c = if found.is_some() { &self.counters.hits } else { &self.counters.misses };
        c.fetch_add(1, Ordering::Relaxed);
        found
    }

    /// Like [`get`](Self::get) but without counting a hit or a miss: the caller counts the outcome of the whole request.
    /// The third value is the entry's own TTL in seconds (age + remaining freshness = TTL).
    pub fn lookup(&self, key: &str, now: Instant) -> Option<(String, u64, u64)> {
        let mut g = self.lock();
        let expired = g.map.get(key).is_some_and(|e| e.expires <= now);
        if expired {
            if let Some(e) = g.map.remove(key) {
                g.bytes -= e.value.len();
                self.counters.expirations.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        g.tick += 1;
        let tick = g.tick;
        let e = g.map.get_mut(key)?;
        e.used = tick;
        Some((e.value.clone(), now.saturating_duration_since(e.inserted).as_secs(), e.expires.saturating_duration_since(e.inserted).as_secs()))
    }

    /// Become the one request that computes `key`, or learn that another request already is.
    pub fn claim(&self, key: &str) -> Claim {
        let mut flights = self.flights.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rx) = flights.get(key) {
            return Claim::Wait(rx.clone());
        }
        let (tx, rx) = tokio::sync::watch::channel(());
        flights.insert(key.to_string(), rx);
        Claim::Owner(Flight { key: key.to_string(), flights: self.flights.clone(), _done: tx })
    }

    /// A request answered from the cache that saved `questions` questions and `input_tokens` input tokens.
    pub fn note_hit(&self, questions: u64, input_tokens: u64, coalesced: bool) {
        let c = &self.counters;
        c.hits.fetch_add(1, Ordering::Relaxed);
        c.avoided_questions.fetch_add(questions, Ordering::Relaxed);
        c.avoided_input_tokens.fetch_add(input_tokens, Ordering::Relaxed);
        if coalesced {
            c.coalesced.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A cache-enabled request that went to the model.
    pub fn note_miss(&self) {
        self.counters.misses.fetch_add(1, Ordering::Relaxed);
    }

    /// A request that did not use the cache; `reason` is why when the request asked for it
    /// (`scope_unsupported`, `cache_disabled` or `versions_missing`).
    pub fn note_bypass(&self, reason: Option<&str>) {
        self.counters.bypass.fetch_add(1, Ordering::Relaxed);
        match reason {
            Some("scope_unsupported") => self.counters.degraded_scope_unsupported.fetch_add(1, Ordering::Relaxed),
            Some("cache_disabled") => self.counters.degraded_cache_disabled.fetch_add(1, Ordering::Relaxed),
            Some("versions_missing") => self.counters.degraded_versions_missing.fetch_add(1, Ordering::Relaxed),
            _ => 0,
        };
    }

    /// How long the first cache lookup of a request took, hit or miss.
    pub fn observe_lookup(&self, d: Duration) {
        self.lookup_latency.observe(d);
    }

    /// Time from the request's arrival to a ready cached response (not for a request that waited for another).
    pub fn observe_hit(&self, d: Duration) {
        self.hit_latency.observe(d);
    }

    pub fn lookup_latency(&self) -> &LatencyHistogram {
        &self.lookup_latency
    }

    pub fn hit_latency(&self) -> &LatencyHistogram {
        &self.hit_latency
    }

    /// Store an answer. An answer larger than the whole byte budget is not stored; returns whether it was.
    pub fn put(&self, key: String, tenant: &str, value: String, ttl: Duration, now: Instant) -> bool {
        if value.len() > self.max_bytes {
            self.counters.skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut g = self.lock();
        if let Some(old) = g.map.remove(&key) {
            g.bytes -= old.value.len();
        }
        let expired: Vec<String> =
            g.map.iter().filter(|(_, e)| e.expires <= now).map(|(k, _)| k.clone()).collect();
        for k in expired {
            if let Some(e) = g.map.remove(&k) {
                g.bytes -= e.value.len();
                self.counters.expirations.fetch_add(1, Ordering::Relaxed);
            }
        }
        while g.map.len() >= self.max_entries || g.bytes + value.len() > self.max_bytes {
            let Some(oldest) = g.map.iter().min_by_key(|(_, e)| e.used).map(|(k, _)| k.clone()) else { break };
            if let Some(e) = g.map.remove(&oldest) {
                g.bytes -= e.value.len();
                self.counters.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        g.tick += 1;
        let used = g.tick;
        g.bytes += value.len();
        g.map.insert(key, Entry { tenant: tenant.to_string(), value, inserted: now, expires: now + ttl, used });
        self.counters.stores.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Drop every entry of `tenant`, or every entry when `tenant` is `None`; returns how many were dropped.
    /// A tenant's flush never touches another tenant's entries.
    pub fn flush(&self, tenant: Option<&str>) -> usize {
        let mut g = self.lock();
        let doomed: Vec<String> = g
            .map
            .iter()
            .filter(|(_, e)| tenant.is_none_or(|t| e.tenant == t))
            .map(|(k, _)| k.clone())
            .collect();
        for k in &doomed {
            if let Some(e) = g.map.remove(k) {
                g.bytes -= e.value.len();
            }
        }
        self.counters.flushed.fetch_add(doomed.len() as u64, Ordering::Relaxed);
        doomed.len()
    }

    /// An answer that was deliberately not stored (a refusal or a degraded answer).
    pub fn note_skipped(&self) {
        self.counters.skipped.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> CacheStats {
        let g = self.lock();
        let c = &self.counters;
        CacheStats {
            hits: c.hits.load(Ordering::Relaxed),
            misses: c.misses.load(Ordering::Relaxed),
            stores: c.stores.load(Ordering::Relaxed),
            skipped: c.skipped.load(Ordering::Relaxed),
            evictions: c.evictions.load(Ordering::Relaxed),
            expirations: c.expirations.load(Ordering::Relaxed),
            flushed: c.flushed.load(Ordering::Relaxed),
            coalesced: c.coalesced.load(Ordering::Relaxed),
            bypass: c.bypass.load(Ordering::Relaxed),
            avoided_questions: c.avoided_questions.load(Ordering::Relaxed),
            avoided_input_tokens: c.avoided_input_tokens.load(Ordering::Relaxed),
            degraded_scope_unsupported: c.degraded_scope_unsupported.load(Ordering::Relaxed),
            degraded_cache_disabled: c.degraded_cache_disabled.load(Ordering::Relaxed),
            degraded_versions_missing: c.degraded_versions_missing.load(Ordering::Relaxed),
            entries: g.map.len() as u64,
            bytes: g.bytes as u64,
        }
    }

    pub fn len(&self) -> usize {
        self.lock().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        self.lock().bytes
    }
}

/// Hex fingerprint (`crypto::Fingerprinter`) of `parts`, each length-prefixed so that no two different part lists share a digest.
pub fn digest(parts: &[&[u8]]) -> String {
    let mut h = laiath_model::crypto::Fingerprinter::new();
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    laiath_model::crypto::hex(&h.finish())
}

/// Hex fingerprint of a file's content, streamed.
pub fn file_digest(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut h = laiath_model::crypto::Fingerprinter::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(laiath_model::crypto::hex(&h.finish()))
}

/// Everything that can change an answer, in one digest: the model's identity (weights + decision config),
/// the mode and AutoThink settings, the per-request think control and budget, the parsed request, the tenant
/// partition and the caller's version tags.
pub struct KeyParts<'a> {
    pub model_identity: &'a str,
    pub settings: &'a str,
    pub request: &'a str,
    pub tenant: &'a str,
    pub versions: &'a [(String, String)],
}

/// Version of the key construction below; part of every key and echoed in the receipt (`key_version`).
/// Bump it whenever the way a key is built changes, so that older entries can never be hit.
pub const KEY_SCHEMA_VERSION: u32 = 1;

/// Remaining freshness of an entry of `ttl_s` seconds that is `age_s` old (`age_s + expires_in_s == ttl_s` while fresh).
pub fn expires_in_s(ttl_s: u64, age_s: u64) -> u64 {
    ttl_s.saturating_sub(age_s)
}

/// The version tags a `tenant` request must all carry to be cached; an absent tag, or an absent or empty `versions` object, is
/// served uncached (`versions_missing`). A tag that is present with an empty-string value is malformed and stays a 400.
/// That these three names are the contract is our assumption (the formal issue names the three dependencies, not the tags).
pub const REQUIRED_VERSION_TAGS: [&str; 3] = ["schema", "policy", "external_state"];

pub fn key(p: &KeyParts) -> String {
    key_at_version(p, KEY_SCHEMA_VERSION)
}

fn key_at_version(p: &KeyParts, key_version: u32) -> String {
    let versions: String = p.versions.iter().map(|(k, v)| format!("{k}={v}\u{1}")).collect();
    digest(&[
        b"laiath-decisions-cache",
        &key_version.to_le_bytes(),
        p.model_identity.as_bytes(),
        p.settings.as_bytes(),
        p.request.as_bytes(),
        p.tenant.as_bytes(),
        versions.as_bytes(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! t1 {
        ($($item:item)*) => {$(
            #[laiath_test_macros::laiath_test(
                wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
                model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
                judgment = "deterministic-assert"
            )]
            #[test]
            $item
        )*};
    }

    fn s(v: &str) -> String {
        v.to_string()
    }

    t1! {
        fn get_after_put_then_expiry() {
            let c = DecisionCache::default();
            let t0 = Instant::now();
            assert!(c.put(s("k"), "t", s("v"), Duration::from_secs(10), t0));
            assert_eq!(c.get("k", t0 + Duration::from_secs(4)), Some((s("v"), 4)));
            assert_eq!(c.get("k", t0 + Duration::from_secs(10)), None, "expired at the TTL");
            assert_eq!((c.len(), c.bytes()), (0, 0), "an expired entry is dropped");
            assert_eq!(c.get("missing", t0), None);
        }
    }

    t1! {
        fn replace_keeps_the_byte_count_right() {
            let c = DecisionCache::default();
            let t0 = Instant::now();
            c.put(s("k"), "t", s("aaaa"), Duration::from_secs(10), t0);
            c.put(s("k"), "t", s("bb"), Duration::from_secs(10), t0);
            assert_eq!((c.len(), c.bytes()), (1, 2));
        }
    }

    t1! {
        fn least_recently_used_goes_first_by_entries() {
            let c = DecisionCache::with_limits(2, MAX_BYTES);
            let t0 = Instant::now();
            let ttl = Duration::from_secs(100);
            c.put(s("a"), "t", s("1"), ttl, t0);
            c.put(s("b"), "t", s("2"), ttl, t0);
            assert!(c.get("a", t0).is_some(), "a is now more recently used than b");
            c.put(s("c"), "t", s("3"), ttl, t0);
            assert!(c.get("b", t0).is_none());
            assert!(c.get("a", t0).is_some() && c.get("c", t0).is_some());
        }
    }

    t1! {
        fn byte_budget_evicts_and_refuses_oversize() {
            let c = DecisionCache::with_limits(100, 10);
            let t0 = Instant::now();
            let ttl = Duration::from_secs(100);
            assert!(c.put(s("a"), "t", s("123456"), ttl, t0));
            assert!(c.put(s("b"), "t", s("123456"), ttl, t0));
            assert!(c.get("a", t0).is_none() && c.get("b", t0).is_some());
            assert!(c.bytes() <= 10);
            assert!(!c.put(s("big"), "t", "x".repeat(11), ttl, t0), "bigger than the whole budget is not stored");
        }
    }

    t1! {
        fn key_changes_with_every_part_and_is_unambiguous() {
            let v = vec![(s("policy"), s("7"))];
            let base = KeyParts { model_identity: "m", settings: "s", request: "r", tenant: "t", versions: &v };
            let k0 = key(&base);
            assert_eq!(k0, key(&KeyParts { versions: &v, ..base }));
            let v2 = vec![(s("policy"), s("8"))];
            for (what, k) in [
                ("model", key(&KeyParts { model_identity: "m2", settings: "s", request: "r", tenant: "t", versions: &v })),
                ("settings", key(&KeyParts { model_identity: "m", settings: "s2", request: "r", tenant: "t", versions: &v })),
                ("request", key(&KeyParts { model_identity: "m", settings: "s", request: "r2", tenant: "t", versions: &v })),
                ("tenant", key(&KeyParts { model_identity: "m", settings: "s", request: "r", tenant: "t2", versions: &v })),
                ("versions", key(&KeyParts { model_identity: "m", settings: "s", request: "r", tenant: "t", versions: &v2 })),
            ] {
                assert_ne!(k, k0, "{what} must change the key");
            }
            // field boundaries cannot be shifted: ("ab","c") and ("a","bc") differ
            let a = key(&KeyParts { model_identity: "ab", settings: "c", request: "r", tenant: "t", versions: &v });
            let b = key(&KeyParts { model_identity: "a", settings: "bc", request: "r", tenant: "t", versions: &v });
            assert_ne!(a, b);
        }
    }

    t1! {
        fn key_schema_version_is_part_of_the_key() {
            let v = vec![(s("policy"), s("7"))];
            let p = KeyParts { model_identity: "m", settings: "s", request: "r", tenant: "t", versions: &v };
            assert_eq!(key(&p), key_at_version(&p, KEY_SCHEMA_VERSION));
            assert_ne!(key_at_version(&p, KEY_SCHEMA_VERSION), key_at_version(&p, KEY_SCHEMA_VERSION + 1), "a bump changes every key");
            // an entry stored under the old key is a miss under the new one
            let c = DecisionCache::with_limits(8, 1024);
            let t0 = Instant::now();
            assert!(c.put(key_at_version(&p, KEY_SCHEMA_VERSION), "t", s("v"), Duration::from_secs(10), t0));
            assert!(c.get(&key_at_version(&p, KEY_SCHEMA_VERSION), t0).is_some());
            assert!(c.get(&key_at_version(&p, KEY_SCHEMA_VERSION + 1), t0).is_none());
        }
    }

    t1! {
        fn age_plus_remaining_is_the_entry_ttl_after_time_has_passed() {
            let c = DecisionCache::with_limits(8, 1024);
            let t0 = Instant::now();
            assert!(c.put(s("k"), "t", s("v"), Duration::from_secs(60), t0));
            for age in [0u64, 7, 59] {
                let (_, a, ttl) = c.lookup("k", t0 + Duration::from_secs(age)).expect("fresh");
                assert_eq!((a, ttl, a + expires_in_s(ttl, a)), (age, 60, 60));
            }
        }
    }

    // Pins the inputs of `DecisionModel::identity()` (decisions/config.rs:267-269);
    // a change of `crypto::FINGERPRINT_ALG` changes them on purpose.
    t1! {
        fn digest_and_file_digest_are_pinned_sha256() {
            assert_eq!(
                digest(&[b"abc"]),
                "ce91dc5eec0139adf091900d225971d6ad246a845bad791b5693a9d0d55dd391"
            );
            let d = std::env::temp_dir().join(format!("laiath-cache-pinned-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            let p = d.join("w");
            std::fs::write(&p, b"weights-1").unwrap();
            assert_eq!(
                file_digest(&p).unwrap(),
                "d6d6b238a083cd70d9cca3b4232e0289a0dc5cfaa9644d8af7601f92b5c76f4f"
            );
        }
    }

    t1! {
        fn file_digest_follows_content() {
            let d = std::env::temp_dir().join(format!("laiath-cache-digest-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            let (a, b) = (d.join("a"), d.join("b"));
            std::fs::write(&a, b"weights-1").unwrap();
            std::fs::write(&b, b"weights-1").unwrap();
            assert_eq!(file_digest(&a).unwrap(), file_digest(&b).unwrap());
            std::fs::write(&b, b"weights-2").unwrap();
            assert_ne!(file_digest(&a).unwrap(), file_digest(&b).unwrap());
            assert!(file_digest(&d.join("missing")).is_err());
        }
    }

    t1! {
        fn limits_default_override_and_reject() {
            let none = |_: &str| None::<String>;
            assert_eq!(Limits::from_env_with(&none).unwrap(), Limits::default());
            let set = |n: &str| match n {
                ENV_DEFAULT_TTL_S => Some("30".to_string()),
                ENV_MAX_TTL_S => Some("600".to_string()),
                ENV_MAX_ENTRIES => Some("8".to_string()),
                ENV_MAX_MB => Some("2".to_string()),
                _ => None,
            };
            assert!(Limits::from_env_with(&none).unwrap().enabled, "on by default");
            let off = |n: &str| (n == ENV_ENABLED).then(|| " OFF ".to_string());
            assert!(!Limits::from_env_with(&off).unwrap().enabled);
            let junk = |n: &str| (n == ENV_ENABLED).then(|| "maybe".to_string());
            assert!(Limits::from_env_with(&junk).unwrap_err().contains(ENV_ENABLED));
            let l = Limits::from_env_with(&set).unwrap();
            assert_eq!((l.default_ttl_s, l.max_ttl_s, l.max_entries, l.max_bytes), (30, 600, 8, 2 * 1024 * 1024));
            for (name, bad) in [(ENV_MAX_TTL_S, "abc"), (ENV_MAX_ENTRIES, "0"), (ENV_MAX_MB, "-1"), (ENV_DEFAULT_TTL_S, "1.5")] {
                let get = |n: &str| (n == name).then(|| bad.to_string());
                let e = Limits::from_env_with(&get).unwrap_err();
                assert!(e.contains(name), "{e}");
            }
            let get = |n: &str| (n == ENV_DEFAULT_TTL_S).then(|| "4000".to_string());
            assert!(Limits::from_env_with(&get).unwrap_err().contains("above"), "default above the default max");
        }
    }

    t1! {
        fn stats_count_every_outcome() {
            let c = DecisionCache::with_limits(2, 100);
            let t0 = Instant::now();
            let ttl = Duration::from_secs(10);
            assert!(c.get("a", t0).is_none());
            c.put(s("a"), "t", s("1"), ttl, t0);
            c.put(s("b"), "t", s("2"), ttl, t0);
            assert!(c.get("a", t0).is_some());
            c.put(s("c"), "t", s("3"), ttl, t0); // evicts b
            assert!(c.get("a", t0 + Duration::from_secs(11)).is_none()); // expired
            c.note_skipped();
            assert!(!c.put(s("big"), "t", "x".repeat(101), ttl, t0)); // too big
            let st = c.stats();
            assert_eq!(
                (st.hits, st.misses, st.stores, st.skipped, st.evictions, st.expirations),
                (1, 2, 3, 2, 1, 1)
            );
            assert_eq!((st.entries, st.bytes), (1, 1), "only c is left");
        }
    }

    t1! {
        fn flush_is_per_tenant_or_total_and_counted() {
            let c = DecisionCache::default();
            let t0 = Instant::now();
            let ttl = Duration::from_secs(100);
            c.put(s("a1"), "ta", s("111"), ttl, t0);
            c.put(s("a2"), "ta", s("22"), ttl, t0);
            c.put(s("b1"), "tb", s("3"), ttl, t0);
            assert_eq!(c.flush(Some("nobody")), 0);
            assert_eq!(c.flush(Some("ta")), 2);
            assert!(c.get("a1", t0).is_none() && c.get("a2", t0).is_none());
            assert!(c.get("b1", t0).is_some(), "another tenant's entry survives");
            assert_eq!((c.len(), c.bytes()), (1, 1));
            c.put(s("a3"), "ta", s("4"), ttl, t0);
            assert_eq!(c.flush(None), 2);
            assert_eq!((c.len(), c.bytes(), c.stats().flushed), (0, 0, 4));
        }
    }

    t1! {
        fn stored_answers_come_back_bit_for_bit() {
            // A hit parses the stored text; every probability must come back exactly as the model run returned it.
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            for _ in 0..200_000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = f64::from(f32::from_bits(0x3F00_0000 | (x as u32 & 0x007F_FFFF))) * (1.0 + (x >> 40) as f64 * 1e-12);
                let text = serde_json::json!({"p": v}).to_string();
                let back: serde_json::Value = serde_json::from_str(&text).unwrap();
                assert_eq!(back["p"].as_f64().unwrap().to_bits(), v.to_bits(), "{text}");
            }
        }
    }

    t1! {
        fn latency_histogram_buckets_sum_and_count() {
            let h = LatencyHistogram::default();
            for us in [10u64, 100, 101, 600, 400_000] {
                h.observe(Duration::from_micros(us));
            }
            let c = h.cumulative_seconds();
            assert_eq!(c[0], (0.00005, 1), "10 us is in the first bucket");
            assert_eq!(c[1], (0.0001, 2), "100 us is in the <= 100 us bucket");
            assert_eq!(c[4], (0.001, 4), "600 us is in the <= 1 ms bucket");
            assert_eq!(c[9], (0.25, 4), "400 ms is above every bucket: only sum and count see it");
            assert_eq!(h.count(), 5);
            assert!((h.sum_seconds() - 0.400811).abs() < 1e-9);
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    macro_rules! t1 {
        ($($item:item)*) => {$(
            #[laiath_test_macros::laiath_test(
                wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
                model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
                judgment = "deterministic-assert"
            )]
            #[test]
            $item
        )*};
    }

    fn s(v: &str) -> String {
        v.to_string()
    }

    t1! {
        fn cov_claim_owner_then_wait_then_drop_frees_key() {
            let c = DecisionCache::with_limits(8, 1024);
            let owner = match c.claim("k") {
                Claim::Owner(f) => f,
                Claim::Wait(_) => panic!("first claim must own the key"),
            };
            assert!(matches!(c.claim("k"), Claim::Wait(_)), "second claim waits");
            assert!(matches!(c.claim("other"), Claim::Owner(_)), "another key is free");
            drop(owner);
            assert!(matches!(c.claim("k"), Claim::Owner(_)), "dropping the owner frees the key");
        }
    }

    t1! {
        fn cov_poisoned_locks_recover() {
            let c = Arc::new(DecisionCache::with_limits(8, 1024));
            assert!(c.is_empty());
            let c2 = c.clone();
            let r = std::thread::spawn(move || {
                let _g = c2.inner.lock().unwrap();
                panic!("poison inner");
            })
            .join();
            assert!(r.is_err());
            let c3 = c.clone();
            let r = std::thread::spawn(move || {
                let _g = c3.flights.lock().unwrap();
                panic!("poison flights");
            })
            .join();
            assert!(r.is_err());
            assert!(c.inner.is_poisoned() && c.flights.is_poisoned());
            let t0 = Instant::now();
            assert!(c.put(s("k"), "t", s("v"), Duration::from_secs(10), t0));
            assert_eq!(c.len(), 1);
            assert!(!c.is_empty());
            let owner = c.claim("k");
            assert!(matches!(owner, Claim::Owner(_)));
            drop(owner);
            assert!(matches!(c.claim("k"), Claim::Owner(_)), "drop removed the key despite the poisoned lock");
        }
    }

    t1! {
        fn cov_note_counters_and_bypass_reasons() {
            let c = DecisionCache::with_limits(8, 1024);
            c.note_hit(3, 100, false);
            c.note_hit(2, 50, true);
            c.note_miss();
            for r in [Some("scope_unsupported"), Some("cache_disabled"), Some("versions_missing"), Some("weird"), None] {
                c.note_bypass(r);
            }
            let st = c.stats();
            assert_eq!((st.hits, st.misses, st.coalesced), (2, 1, 1));
            assert_eq!((st.avoided_questions, st.avoided_input_tokens), (5, 150));
            assert_eq!(st.bypass, 5);
            assert_eq!(
                (st.degraded_scope_unsupported, st.degraded_cache_disabled, st.degraded_versions_missing),
                (1, 1, 1)
            );
        }
    }

    t1! {
        fn cov_latency_observers_count_lookup_and_hit() {
            let c = DecisionCache::with_limits(8, 1024);
            assert_eq!((c.lookup_latency().count(), c.hit_latency().count()), (0, 0));
            c.observe_lookup(Duration::from_micros(10));
            c.observe_lookup(Duration::from_micros(20));
            c.observe_hit(Duration::from_micros(500));
            assert_eq!((c.lookup_latency().count(), c.hit_latency().count()), (2, 1));
            assert!((c.lookup_latency().sum_seconds() - 0.00003).abs() < 1e-9);
            assert!((c.hit_latency().sum_seconds() - 0.0005).abs() < 1e-9);
        }
    }

    t1! {
        fn cov_put_drops_expired_entries_on_insert() {
            let c = DecisionCache::with_limits(8, 1024);
            let t0 = Instant::now();
            assert!(c.put(s("old"), "t", s("aa"), Duration::from_secs(1), t0));
            assert!(c.put(s("new"), "t", s("b"), Duration::from_secs(100), t0 + Duration::from_secs(10)));
            let st = c.stats();
            assert_eq!(st.expirations, 1, "the expired entry was dropped by the insert");
            assert_eq!((st.entries, st.bytes), (1, 1));
        }
    }

    t1! {
        fn cov_file_digest_read_error_on_directory() {
            let d = std::env::temp_dir().join(format!("laiath-cache-cov-dir-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            let e = file_digest(&d).unwrap_err();
            assert!(e.contains("cannot open") || e.contains("cannot read"), "{e}");
        }
    }
}
