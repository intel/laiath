// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! In-memory `previous_response_id` store for the Responses API surface.
//!
//! Always compiled (no axum dependency) so its tests run under a plain
//! `cargo test -p laiath-api` without the `sycl`/`http` feature pair --
//! mirrors `schema.rs`'s "no axum dep" contract (see `mod.rs`).
//!
//! Bounded by entry count (`MAX_ENTRIES`), aggregate byte size
//! (`MAX_TOTAL_BYTES`), and per-entry TTL (`TTL`). Eviction is lazy: it only
//! runs inside `insert`/`insert_at`, never via a background task.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::protocol::openai::schema::Message;

const MAX_ENTRIES: usize = 1024;
const MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024;
const TTL: Duration = Duration::from_secs(3600);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseStatus {
    InProgress,
    Completed,
    Incomplete,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct StoredResponse {
    pub id: String,
    pub created_at: i64,
    pub model: String,
    pub status: ResponseStatus,
    pub previous_response_id: Option<String>,
    /// The FULL serialized `ResponseObject`, verbatim -- never reassembled
    /// separately from the wire response / SSE terminal payload.
    pub body: serde_json::Value,
    /// Cumulative lowered messages including this turn's assistant reply.
    pub context: Vec<Message>,
    approx_bytes: usize,
    last_touched: Instant,
}

impl StoredResponse {
    /// Compute `approx_bytes` from the entry's own fields. Called once at
    /// construction time by callers before `insert`.
    fn compute_approx_bytes(
        id: &str,
        model: &str,
        body: &serde_json::Value,
        context: &[Message],
    ) -> usize {
        let mut n = body.to_string().len() + id.len() + model.len();
        for m in context {
            n += m.role.len();
            if let Some(c) = &m.content {
                n += c.len();
            }
        }
        n
    }

    /// Build a new entry, computing `approx_bytes` and stamping
    /// `last_touched` to `now`.
    #[allow(clippy::too_many_arguments)] // public constructor; a params struct would change the API
    pub fn new(
        id: String,
        created_at: i64,
        model: String,
        status: ResponseStatus,
        previous_response_id: Option<String>,
        body: serde_json::Value,
        context: Vec<Message>,
        now: Instant,
    ) -> Self {
        let approx_bytes = Self::compute_approx_bytes(&id, &model, &body, &context);
        Self {
            id,
            created_at,
            model,
            status,
            previous_response_id,
            body,
            context,
            approx_bytes,
            last_touched: now,
        }
    }
}

struct StoreInner {
    map: HashMap<String, StoredResponse>,
    total_bytes: usize,
}

pub struct ResponseStore {
    inner: Mutex<StoreInner>,
}

impl ResponseStore {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(StoreInner {
                map: HashMap::new(),
                total_bytes: 0,
            }),
        }
    }

    pub fn insert(&self, entry: StoredResponse) {
        self.insert_at(entry, Instant::now());
    }

    pub fn get(&self, id: &str) -> Option<serde_json::Value> {
        self.get_at(id, Instant::now())
    }

    pub fn context_of(&self, id: &str) -> Option<Vec<Message>> {
        self.context_of_at(id, Instant::now())
    }

    pub fn finish(
        &self,
        id: &str,
        status: ResponseStatus,
        body: serde_json::Value,
        context: Vec<Message>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = inner.map.get_mut(id) {
            let old_bytes = existing.approx_bytes;
            let approx_bytes =
                StoredResponse::compute_approx_bytes(&existing.id, &existing.model, &body, &context);
            existing.status = status;
            existing.body = body;
            existing.context = context;
            existing.approx_bytes = approx_bytes;
            existing.last_touched = Instant::now();
            inner.total_bytes = inner.total_bytes.saturating_sub(old_bytes) + approx_bytes;
        }
    }

    // -- internal, testable-with-synthetic-Instant variants -----------------

    fn insert_at(&self, entry: StoredResponse, now: Instant) {
        let mut inner = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::sweep_locked(&mut inner, now);
        inner.total_bytes += entry.approx_bytes;
        if let Some(old) = inner.map.insert(entry.id.clone(), entry) {
            inner.total_bytes = inner.total_bytes.saturating_sub(old.approx_bytes);
        }
        Self::sweep_locked(&mut inner, now);
    }

    /// Returns `None` (without mutating the map) when the entry is TTL-
    /// expired -- actual eviction/reap only happens lazily inside
    /// `insert`/`insert_at` (see `sweep_locked`), never here.
    fn get_at(&self, id: &str, now: Instant) -> Option<serde_json::Value> {
        let mut inner = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = inner.map.get_mut(id)?;
        if now.duration_since(entry.last_touched) > TTL {
            return None;
        }
        entry.last_touched = now;
        Some(entry.body.clone())
    }

    /// Same TTL/LRU-refresh semantics as `get_at`, PLUS a status gate: only
    /// `Completed`/`Incomplete` entries carry a real, usable assistant turn.
    /// An `InProgress` entry's context is still the pre-generation prompt
    /// (the assistant reply is only appended at `finish`), so continuing off
    /// it would silently DROP the prior turn; `Failed`/`Cancelled` entries
    /// have no trustworthy assistant turn either. All three return `None`,
    /// which the handler surfaces as a 400.
    fn context_of_at(&self, id: &str, now: Instant) -> Option<Vec<Message>> {
        let mut inner = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = inner.map.get_mut(id)?;
        if now.duration_since(entry.last_touched) > TTL {
            return None;
        }
        if !matches!(entry.status, ResponseStatus::Completed | ResponseStatus::Incomplete) {
            return None;
        }
        entry.last_touched = now;
        Some(entry.context.clone())
    }

    /// TTL reap + bound-eviction (LRU by `last_touched`). Called while the
    /// lock is already held.
    fn sweep_locked(inner: &mut StoreInner, now: Instant) {
        // 1. TTL reap.
        let expired_ids: Vec<String> = inner
            .map
            .iter()
            .filter(|(_, e)| now.duration_since(e.last_touched) > TTL)
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired_ids {
            if let Some(e) = inner.map.remove(&id) {
                inner.total_bytes = inner.total_bytes.saturating_sub(e.approx_bytes);
            }
        }

        // 2. Bound eviction: evict smallest-`last_touched` entries while
        // over either bound.
        while inner.map.len() > MAX_ENTRIES || inner.total_bytes > MAX_TOTAL_BYTES {
            let oldest_id = inner
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_touched)
                .map(|(id, _)| id.clone());
            let Some(oldest_id) = oldest_id else { break };
            if let Some(e) = inner.map.remove(&oldest_id) {
                inner.total_bytes = inner.total_bytes.saturating_sub(e.approx_bytes);
            } else {
                break;
            }
        }
    }
}

impl Default for ResponseStore {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, now: Instant) -> StoredResponse {
        StoredResponse::new(
            id.to_string(),
            0,
            "local".to_string(),
            ResponseStatus::Completed,
            None,
            serde_json::json!({"id": id}),
            vec![Message {
                role: "user".to_string(),
                content: Some("hi".to_string()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
            now,
        )
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_insert_get_roundtrip_and_unknown_id() {
        let store = ResponseStore::new();
        let now = Instant::now();
        store.insert_at(entry("resp_1", now), now);
        let got = store.get_at("resp_1", now).unwrap();
        assert_eq!(got, serde_json::json!({"id": "resp_1"}));
        assert!(store.get_at("resp_unknown", now).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_context_of_returns_stored_messages() {
        let store = ResponseStore::new();
        let now = Instant::now();
        store.insert_at(entry("resp_1", now), now);
        let ctx = store.context_of_at("resp_1", now).unwrap();
        assert_eq!(ctx.len(), 1);
        assert_eq!(ctx[0].role, "user");
        assert_eq!(ctx[0].content.as_deref(), Some("hi"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_context_of_gates_on_terminal_status() {
        let now = Instant::now();

        // InProgress -> None (context has no assistant reply yet).
        let store = ResponseStore::new();
        let mut e = entry("resp_ip", now);
        e.status = ResponseStatus::InProgress;
        store.insert_at(e, now);
        assert!(
            store.context_of_at("resp_ip", now).is_none(),
            "in_progress entry must not be continuable"
        );

        // Failed -> None.
        let mut e = entry("resp_failed", now);
        e.status = ResponseStatus::Failed;
        store.insert_at(e, now);
        assert!(
            store.context_of_at("resp_failed", now).is_none(),
            "failed entry must not be continuable"
        );

        // Cancelled -> None.
        let mut e = entry("resp_cancelled", now);
        e.status = ResponseStatus::Cancelled;
        store.insert_at(e, now);
        assert!(
            store.context_of_at("resp_cancelled", now).is_none(),
            "cancelled entry must not be continuable"
        );

        // Completed -> Some.
        store.insert_at(entry("resp_done", now), now);
        assert!(store.context_of_at("resp_done", now).is_some());

        // Incomplete -> Some (a real, truncated assistant turn).
        let mut e = entry("resp_incomplete", now);
        e.status = ResponseStatus::Incomplete;
        store.insert_at(e, now);
        assert!(store.context_of_at("resp_incomplete", now).is_some());

        // `get` is NOT status-gated: an in_progress body is still readable.
        assert!(store.get_at("resp_ip", now).is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_context_of_becomes_available_after_finish() {
        let store = ResponseStore::new();
        let now = Instant::now();
        let mut e = entry("resp_1", now);
        e.status = ResponseStatus::InProgress;
        store.insert_at(e, now);
        assert!(store.context_of_at("resp_1", now).is_none());

        store.finish(
            "resp_1",
            ResponseStatus::Completed,
            serde_json::json!({"id": "resp_1", "status": "completed"}),
            vec![Message {
                role: "assistant".to_string(),
                content: Some("done".to_string()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
        );
        let ctx = store.context_of_at("resp_1", now).expect("completed entry is continuable");
        assert_eq!(ctx[0].role, "assistant");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_finish_overwrites_but_preserves_id_and_created_at() {
        let store = ResponseStore::new();
        let now = Instant::now();
        let mut e = entry("resp_1", now);
        e.created_at = 12345;
        e.status = ResponseStatus::InProgress;
        store.insert_at(e, now);

        let new_body = serde_json::json!({"id": "resp_1", "status": "completed"});
        let new_ctx = vec![Message {
            role: "assistant".to_string(),
            content: Some("done".to_string()),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }];
        store.finish("resp_1", ResponseStatus::Completed, new_body.clone(), new_ctx.clone());

        let got = store.get_at("resp_1", now).unwrap();
        assert_eq!(got, new_body);
        let ctx = store.context_of_at("resp_1", now).unwrap();
        assert_eq!(ctx[0].content.as_deref(), Some("done"));

        // id + created_at preserved: check via the internal map directly.
        let inner = store.inner.lock().unwrap();
        let stored = inner.map.get("resp_1").unwrap();
        assert_eq!(stored.id, "resp_1");
        assert_eq!(stored.created_at, 12345);
        assert_eq!(stored.status, ResponseStatus::Completed);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_lru_cap_evicts_oldest_touched() {
        let store = ResponseStore::new();
        let base = Instant::now();
        for i in 0..MAX_ENTRIES {
            let t = base + Duration::from_millis(i as u64);
            store.insert_at(entry(&format!("resp_{i}"), t), t);
        }
        // One more insert triggers eviction of the oldest-touched (resp_0).
        let t_last = base + Duration::from_millis(MAX_ENTRIES as u64);
        store.insert_at(entry("resp_new", t_last), t_last);

        let inner = store.inner.lock().unwrap();
        assert_eq!(inner.map.len(), MAX_ENTRIES);
        assert!(!inner.map.contains_key("resp_0"), "oldest-touched must be evicted");
        assert!(inner.map.contains_key("resp_new"), "newest must be present");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_get_refreshes_lru_order() {
        let store = ResponseStore::new();
        let base = Instant::now();
        for i in 0..MAX_ENTRIES {
            let t = base + Duration::from_millis(i as u64);
            store.insert_at(entry(&format!("resp_{i}"), t), t);
        }
        // Touch resp_0 so it's no longer the oldest.
        let t_touch = base + Duration::from_millis(MAX_ENTRIES as u64);
        store.get_at("resp_0", t_touch);

        // Now insert one more; resp_1 (next-oldest untouched) should evict,
        // not resp_0.
        let t_last = t_touch + Duration::from_millis(1);
        store.insert_at(entry("resp_new", t_last), t_last);

        let inner = store.inner.lock().unwrap();
        assert!(inner.map.contains_key("resp_0"), "touched entry must survive");
        assert!(!inner.map.contains_key("resp_1"), "next-oldest untouched entry must be evicted");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_byte_cap_evicts_and_stays_consistent() {
        let store = ResponseStore::new();
        let base = Instant::now();
        // Build entries with a large body so a handful exceed MAX_TOTAL_BYTES.
        let big_text = "x".repeat(1024 * 1024); // 1 MiB
        let n = (MAX_TOTAL_BYTES / (1024 * 1024)) + 4;
        for i in 0..n {
            let t = base + Duration::from_millis(i as u64);
            let e = StoredResponse::new(
                format!("resp_{i}"),
                0,
                "local".to_string(),
                ResponseStatus::Completed,
                None,
                serde_json::json!({"id": format!("resp_{i}"), "text": big_text}),
                Vec::new(),
                t,
            );
            store.insert_at(e, t);
        }
        let inner = store.inner.lock().unwrap();
        assert!(
            inner.total_bytes <= MAX_TOTAL_BYTES,
            "total_bytes ({}) must stay within MAX_TOTAL_BYTES ({})",
            inner.total_bytes,
            MAX_TOTAL_BYTES
        );
        // Recompute total_bytes from scratch and verify it matches the
        // tracked counter (accounting consistency).
        let recomputed: usize = inner.map.values().map(|e| e.approx_bytes).sum();
        assert_eq!(recomputed, inner.total_bytes);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_ttl_expiry_not_returned_and_swept_on_next_insert() {
        let store = ResponseStore::new();
        let t0 = Instant::now();
        store.insert_at(entry("resp_old", t0), t0);

        let t1 = t0 + TTL + Duration::from_secs(1);
        // get_at at t1 must not return the expired entry.
        assert!(store.get_at("resp_old", t1).is_none());

        // A fresh insert at t1 must sweep the (already-removed-by-get, but
        // verify independently) expired entry away from the map.
        store.insert_at(entry("resp_new", t1), t1);
        let inner = store.inner.lock().unwrap();
        assert!(!inner.map.contains_key("resp_old"), "expired entry must be swept");
        assert!(inner.map.contains_key("resp_new"));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24a1_default_store_is_empty_and_usable() {
        let store = ResponseStore::default();
        assert!(store.get("resp_none").is_none());
        let now = Instant::now();
        store.insert_at(
            StoredResponse::new(
                "resp_d".to_string(), 0, "local".to_string(), ResponseStatus::Completed, None,
                serde_json::json!({"id": "resp_d"}), Vec::new(), now,
            ),
            now,
        );
        assert_eq!(store.get_at("resp_d", now), Some(serde_json::json!({"id": "resp_d"})));
    }
}
