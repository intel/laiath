// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bounded LRU cache from `schema_hash` -> compiled `Arc<TopLevelGrammar>`.
//!
//! Grammar compilation is ~10-50ms per call; identical request payloads
//! should never pay that cost twice. The cache is keyed on a 128-bit
//! fingerprint (`laiath_model::crypto`) of the canonical serialised schema (workspace-wide `preserve_order`
//! makes key ordering stable between client calls).

use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use llguidance::api::TopLevelGrammar;
use lru::LruCache;
use serde_json::Value;

use crate::GrammarError;

/// Default capacity — 256 entries is plenty for typical OpenAI tool
/// payloads which have a very small unique-schema fingerprint.
pub const DEFAULT_CAPACITY: usize = 256;

/// Cache of compiled grammars, safe for concurrent access.
pub struct GrammarCache {
    inner: Mutex<LruCache<u128, Arc<TopLevelGrammar>>>,
}

impl GrammarCache {
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("capacity always >= 1");
        Self {
            inner: Mutex::new(LruCache::new(cap)),
        }
    }

    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }

    /// Fetch the cached grammar, or build+insert one via `build_fn`.
    pub fn get_or_build(
        &self,
        key: u128,
        build_fn: impl FnOnce() -> Result<TopLevelGrammar, GrammarError>,
    ) -> Result<Arc<TopLevelGrammar>, GrammarError> {
        {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| GrammarError::Runtime(format!("grammar cache poisoned: {e}")))?;
            if let Some(entry) = guard.get(&key) {
                return Ok(entry.clone());
            }
        }
        let built = Arc::new(build_fn()?);
        let mut guard = self
            .inner
            .lock()
            .map_err(|e| GrammarError::Runtime(format!("grammar cache poisoned: {e}")))?;
        guard.put(key, built.clone());
        Ok(built)
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for GrammarCache {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

/// Compute a stable 128-bit key from an arbitrary JSON schema. Relies on
/// `serde_json::preserve_order` (enabled workspace-wide) to produce
/// deterministic output for identical client payloads.
pub fn schema_hash(schema: &Value) -> u128 {
    let bytes = serde_json::to_vec(schema).unwrap_or_default();
    laiath_model::crypto::fingerprint_u128(&bytes)
}

/// Combine a stable discriminator with a JSON schema hash. Used to keep
/// `tool_choice=required`, `tool_choice={name:X}`, and `response_format`
/// grammars in separate key spaces even when they share payloads.
pub fn keyed_schema_hash(kind: &str, schema: &Value) -> u128 {
    let mut hasher = laiath_model::crypto::Fingerprinter::new();
    hasher.update(kind.as_bytes());
    hasher.update(&[0u8]);
    let bytes = serde_json::to_vec(schema).unwrap_or_default();
    hasher.update(&bytes);
    hasher.finish_u128()
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;
    use llguidance::api::TopLevelGrammar;
    use serde_json::json;

    fn dummy_grammar() -> TopLevelGrammar {
        TopLevelGrammar::from_lark("start: \"x\"".to_string())
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cache_returns_same_arc_on_second_call() {
        let c = GrammarCache::with_default_capacity();
        let g1 = c.get_or_build(42, || Ok(dummy_grammar())).unwrap();
        let g2 = c.get_or_build(42, || panic!("should not rebuild")).unwrap();
        assert!(Arc::ptr_eq(&g1, &g2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cache_distinct_keys_are_isolated() {
        let c = GrammarCache::with_default_capacity();
        let g1 = c.get_or_build(1, || Ok(dummy_grammar())).unwrap();
        let g2 = c.get_or_build(2, || Ok(dummy_grammar())).unwrap();
        assert!(!Arc::ptr_eq(&g1, &g2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_hash_is_deterministic() {
        let s = json!({"type":"object","properties":{"a":{"type":"string"}}});
        assert_eq!(schema_hash(&s), schema_hash(&s));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn keyed_hash_separates_kinds() {
        let s = json!({"type":"object"});
        assert_ne!(
            keyed_schema_hash("tool_choice:required", &s),
            keyed_schema_hash("response_format", &s)
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn key_u128_separates_one_byte_and_matches_fingerprinter() {
        let a = json!({"type":"object","x":"a"});
        let b = json!({"type":"object","x":"b"});
        assert_ne!(schema_hash(&a), schema_hash(&b));
        assert_ne!(keyed_schema_hash("k1", &a), keyed_schema_hash("k2", &a));
        let mut f = laiath_model::crypto::Fingerprinter::new();
        f.update(b"k1");
        f.update(&[0u8]);
        f.update(&serde_json::to_vec(&a).unwrap());
        let expect: u128 = f.finish_u128();
        assert_eq!(keyed_schema_hash("k1", &a), expect);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn dummy() -> TopLevelGrammar {
        TopLevelGrammar::from_lark("start: \"x\"".to_string())
    }

    fn poison(c: &Arc<GrammarCache>) {
        let c2 = c.clone();
        let r = std::thread::spawn(move || {
            let _g = c2.inner.lock().unwrap();
            panic!("poison the grammar cache lock");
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
    fn wp27b1_is_empty_tracks_len() {
        let c = GrammarCache::new(4);
        assert!(c.is_empty());
        c.get_or_build(7, || Ok(dummy())).unwrap();
        assert!(!c.is_empty());
        assert_eq!(c.len(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_default_uses_default_capacity() {
        let c = GrammarCache::default();
        assert_eq!(c.inner.lock().unwrap().cap().get(), DEFAULT_CAPACITY);
        assert!(c.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_poisoned_lookup_lock_errors_and_len_is_zero() {
        let c = Arc::new(GrammarCache::new(4));
        poison(&c);
        let e = c.get_or_build(1, || Ok(dummy())).unwrap_err();
        assert!(format!("{e}").contains("grammar cache poisoned"), "{e}");
        assert_eq!(c.len(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_poisoned_insert_lock_errors() {
        let c = Arc::new(GrammarCache::new(4));
        let c_in = c.clone();
        let e = c
            .get_or_build(1, || {
                poison(&c_in);
                Ok(dummy())
            })
            .unwrap_err();
        assert!(format!("{e}").contains("grammar cache poisoned"), "{e}");
    }
}
