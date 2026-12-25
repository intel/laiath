// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Admin-surface endpoints for the Wave C session-aware cache-lifecycle
//! control verbs (`docs/architecture/session-aware-cache-lifecycle.md`,
//! commit C6).
//!
//! `POST /v1/admin/cache/open_session`  — `OpenCacheSession`
//! `POST /v1/admin/cache/set_priority`  — `SetSessionPriority`
//! `POST /v1/admin/cache/pin`           — `PinSession`
//! `POST /v1/admin/cache/demote`        — `DemoteSession`
//! `POST /v1/admin/cache/release`       — `ReleaseSession`
//!
//! All five dispatch through the single `engine_cache_control` ABI verb
//! (`laiath-engine`'s `cache_session_verbs::cache_control_dispatch` owns the
//! actual `RadixTree`/registry translation — see that function for the exact
//! `payload_json` shape per verb, which this file's `status_for_outcome`
//! mirrors).
//!
//! Localhost-trust-only (same posture as the other `/v1/admin/*`
//! endpoints — LAIATH binds 127.0.0.1, no auth), matching
//! `handlers/debug_dump.rs` / `handlers/sysman.rs`. This is load-bearing per
//! OQ-5's resolution: the session handle is a server-random `u64` (unguessable
//! by construction) but the verbs that *act on* a handle (`set_priority`,
//! `pin`, `demote`, `release`) are authorized by nothing more than possession
//! of that handle, same as SGLang/vLLM's equivalent verbs.
//!
//! Wire shape: `handle` is a decimal-string `u64` on both request and
//! response (matching `cache_session::parse_handle`'s wire convention
//! engine-side; parsed here with a plain `str::parse::<u64>()` since
//! `laiath-api` cannot reach `laiath-engine`'s internal `parse_handle` across
//! the crate boundary — the ABI variant fields are already bare `u64`, so no
//! cross-crate type is needed).

use abi_stable::std_types::{RNone, RResult, RSome};
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use laiath_engine_abi::{EngineRootRef, RCacheControlVariant};

use crate::state::AppState;

// ---------------------------------------------------------------------
// Request bodies
// ---------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct OpenSessionRequest {
    #[serde(default)]
    pub priority: u32,
    #[serde(default)]
    pub pin_ttl_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct SetPriorityRequest {
    pub handle: String,
    pub priority: u32,
}

#[derive(Debug, Deserialize)]
pub struct PinSessionRequest {
    pub handle: String,
    #[serde(default)]
    pub ttl_ms: Option<u64>,
    /// `"device_only"` or `"fast_hierarchy"` (default) —
    /// `docs/architecture/adr-pin-device-only.md` §6. Omitted/unrecognized
    /// values are treated as `fast_hierarchy` (today's only historical
    /// behavior), not rejected.
    #[serde(default)]
    pub pin_mode: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct HandleOnlyRequest {
    pub handle: String,
}

// ---------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------

/// `POST /v1/admin/cache/open_session`
pub async fn open_session(
    State(state): State<AppState>,
    Json(req): Json<OpenSessionRequest>,
) -> (StatusCode, Json<Value>) {
    let pin_ttl_ms = match req.pin_ttl_ms {
        Some(v) => RSome(v),
        None => RNone,
    };
    let variant = RCacheControlVariant::OpenCacheSession_NE(req.priority, pin_ttl_ms);
    dispatch(state.engine_root, variant).await
}

/// `POST /v1/admin/cache/set_priority`
pub async fn set_priority(
    State(state): State<AppState>,
    Json(req): Json<SetPriorityRequest>,
) -> (StatusCode, Json<Value>) {
    let Some(handle) = parse_handle(&req.handle) else {
        return malformed_handle();
    };
    let variant = RCacheControlVariant::SetSessionPriority_NE(handle, req.priority);
    dispatch(state.engine_root, variant).await
}

/// `POST /v1/admin/cache/pin`
pub async fn pin_session(
    State(state): State<AppState>,
    Json(req): Json<PinSessionRequest>,
) -> (StatusCode, Json<Value>) {
    let Some(handle) = parse_handle(&req.handle) else {
        return malformed_handle();
    };
    let ttl_ms = match req.ttl_ms {
        Some(v) => RSome(v),
        None => RNone,
    };
    let device_only = matches!(req.pin_mode.as_deref(), Some("device_only"));
    let variant = RCacheControlVariant::PinSession_NE(handle, ttl_ms, device_only);
    dispatch(state.engine_root, variant).await
}

/// `POST /v1/admin/cache/demote`
pub async fn demote_session(
    State(state): State<AppState>,
    Json(req): Json<HandleOnlyRequest>,
) -> (StatusCode, Json<Value>) {
    let Some(handle) = parse_handle(&req.handle) else {
        return malformed_handle();
    };
    let variant = RCacheControlVariant::DemoteSession_NE(handle);
    dispatch(state.engine_root, variant).await
}

/// `POST /v1/admin/cache/release`
pub async fn release_session(
    State(state): State<AppState>,
    Json(req): Json<HandleOnlyRequest>,
) -> (StatusCode, Json<Value>) {
    let Some(handle) = parse_handle(&req.handle) else {
        return malformed_handle();
    };
    let variant = RCacheControlVariant::ReleaseSession_NE(handle);
    dispatch(state.engine_root, variant).await
}

// ---------------------------------------------------------------------
// Shared plumbing
// ---------------------------------------------------------------------

/// Parses a wire-format decimal-string handle. Deliberately a plain
/// `u64` parse (not `cache_session::parse_handle`, which is
/// `laiath-engine`-internal and unreachable from this crate) — the ABI
/// variant fields are already bare `u64`, so the engine side applies its
/// own validation (an unknown/malformed handle value resolves to a
/// `not_found` outcome there, never a panic). `0` is rejected here too,
/// matching `cache_session::parse_handle`'s own rejection of `0`
/// (`cache_session.rs:70-75` — the registry counter never issues `0`, so
/// it can only be a client mistake or a probe); rejecting it at this layer
/// as `malformed_handle()` (400) rather than letting it fall through to
/// the engine's `not_found` (404) is a cheap, honest client-error signal.
fn parse_handle(s: &str) -> Option<u64> {
    match s.trim().parse::<u64>() {
        Ok(0) | Err(_) => None,
        Ok(v) => Some(v),
    }
}

fn malformed_handle() -> (StatusCode, Json<Value>) {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": "handle must be a decimal-string u64"})),
    )
}

pub(crate) async fn dispatch(
    engine_root: Option<EngineRootRef>,
    req: laiath_engine_abi::RCacheControl,
) -> (StatusCode, Json<Value>) {
    let Some(root) = engine_root else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "engine not loaded"})),
        );
    };
    let f = root.engine_cache_control();
    match f(req) {
        RResult::ROk(outcome) => {
            let handle = outcome.handle;
            let schema_version = outcome.schema_version;
            let mut payload: Value = match serde_json::from_str(outcome.payload_json.as_str()) {
                Ok(v) => v,
                Err(e) => {
                    // A genuinely unparseable payload from the ABI layer is
                    // a server-side bug (the engine's own JSON construction
                    // is broken), not a client-facing outcome to map via
                    // `status_for_outcome` -- returning early here avoids
                    // silently falling into that function's `_ => 200 OK`
                    // default arm for what is actually a 500-class failure.
                    tracing::error!(error = %e, "engine_cache_control returned unparseable JSON");
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": "engine returned an unparseable cache-control payload"})),
                    );
                }
            };
            let outcome_str = payload
                .get("outcome")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let status = status_for_outcome(&outcome_str);
            if let Value::Object(ref mut map) = payload {
                map.insert("handle".to_string(), Value::String(handle.to_string()));
                map.insert("schema_version".to_string(), json!(schema_version));
            }
            (status, Json(payload))
        }
        RResult::RErr(e) => {
            tracing::warn!(error = %e.message, "engine_cache_control failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.message.into_string()})),
            )
        }
    }
}

/// Maps a `payload_json.outcome` string (see `cache_control_dispatch` in
/// `laiath-engine/src/cache_session_verbs.rs` for the exhaustive source of
/// truth) to an HTTP status. Every outcome not explicitly listed here
/// (`opened`, `ok`, `pinned`, `removed`, `marked_pending_cleanup`,
/// `closed_no_radix`) is a success and falls through to 200.
fn status_for_outcome(outcome: &str) -> StatusCode {
    match outcome {
        "not_found" => StatusCode::NOT_FOUND,
        "over_budget" | "missing_ttl" => StatusCode::CONFLICT,
        "no_radix" => StatusCode::SERVICE_UNAVAILABLE,
        // Not in the design doc's own enumerated list, but the same class of
        // problem (a capacity/resource limit, not a client error) — the
        // registry has a fixed slot budget and this outcome means it is
        // currently full.
        "registry_saturated" => StatusCode::SERVICE_UNAVAILABLE,
        // Reachable only if a future engine build ever sent an unrecognized
        // discriminant back through a verb this handler itself constructed
        // (should not happen in practice — every variant here is one this
        // crate itself built), treated as a server-side condition.
        "unknown_verb" => StatusCode::INTERNAL_SERVER_ERROR,
        _ => StatusCode::OK,
    }
}

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: HTTP
// status-code mapping / handle-parsing has no workload coupling —
// `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. Matches
// `laiath-api/tests/cache_session_admin_endpoints_test.rs`'s own marker
// convention for the same feature area.
#[cfg(test)]
mod tests {
    use super::*;

    /// Every outcome string `cache_control_dispatch`
    /// (`laiath-engine/src/cache_session_verbs.rs`) actually emits, mapped
    /// to the HTTP status this handler must produce for it. Exhaustive by
    /// construction (audit finding, 2026-09-16): a future outcome string
    /// added engine-side with no corresponding case here silently falls
    /// through to 200 OK via `status_for_outcome`'s `_` arm, which this
    /// test cannot catch for a NEW string it doesn't yet know about -- but
    /// it does pin every CURRENTLY known string so a status regression on
    /// an EXISTING outcome fails loudly.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn status_for_outcome_covers_every_known_outcome_string() {
        let cases: &[(&str, StatusCode)] = &[
            ("opened", StatusCode::OK),
            ("registry_saturated", StatusCode::SERVICE_UNAVAILABLE),
            ("no_radix", StatusCode::SERVICE_UNAVAILABLE),
            ("ok", StatusCode::OK),
            ("not_found", StatusCode::NOT_FOUND),
            ("pinned", StatusCode::OK),
            ("over_budget", StatusCode::CONFLICT),
            ("missing_ttl", StatusCode::CONFLICT),
            ("removed", StatusCode::OK),
            ("marked_pending_cleanup", StatusCode::OK),
            ("closed_no_radix", StatusCode::OK),
            ("unknown_verb", StatusCode::INTERNAL_SERVER_ERROR),
        ];
        for (outcome, expected) in cases {
            assert_eq!(
                status_for_outcome(outcome),
                *expected,
                "outcome {outcome:?} must map to {expected:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn status_for_outcome_defaults_unrecognized_strings_to_ok() {
        // Documents the fallback behavior explicitly, so a future reader
        // does not mistake the `_ => OK` arm for an oversight.
        assert_eq!(status_for_outcome("some_future_outcome"), StatusCode::OK);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_handle_rejects_zero_and_garbage_accepts_positive() {
        assert_eq!(parse_handle("0"), None);
        assert_eq!(parse_handle(""), None);
        assert_eq!(parse_handle("abc"), None);
        assert_eq!(parse_handle("-1"), None);
        assert_eq!(parse_handle("7"), Some(7));
        assert_eq!(parse_handle(" 7 "), Some(7));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn cov_state() -> AppState {
        use std::collections::HashMap;
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, OnceLock};

        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new("sys".to_string()),
            model_aliases: Arc::new(HashMap::new()),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics: Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    const NOT_LOADED: &str = "engine not loaded";
    const MALFORMED: &str = "handle must be a decimal-string u64";

    fn h(s: &str) -> String {
        s.to_string()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cache_handlers_return_503_when_engine_root_none() {
        let mut results: Vec<(&str, (StatusCode, Json<Value>))> = Vec::new();
        results.push((
            "open_session",
            open_session(
                State(cov_state()),
                Json(OpenSessionRequest { priority: 1, pin_ttl_ms: Some(10) }),
            )
            .await,
        ));
        results.push((
            "open_session_none_ttl",
            open_session(
                State(cov_state()),
                Json(OpenSessionRequest { priority: 0, pin_ttl_ms: None }),
            )
            .await,
        ));
        results.push((
            "set_priority",
            set_priority(State(cov_state()), Json(SetPriorityRequest { handle: h("7"), priority: 2 })).await,
        ));
        results.push((
            "pin_session",
            pin_session(
                State(cov_state()),
                Json(PinSessionRequest { handle: h("7"), ttl_ms: None, pin_mode: None }),
            )
            .await,
        ));
        results.push((
            "demote_session",
            demote_session(State(cov_state()), Json(HandleOnlyRequest { handle: h("7") })).await,
        ));
        results.push((
            "release_session",
            release_session(State(cov_state()), Json(HandleOnlyRequest { handle: h("7") })).await,
        ));
        for (name, (status, Json(body))) in results {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{name}");
            assert_eq!(body["error"], NOT_LOADED, "{name}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cache_handlers_reject_malformed_handle_with_400() {
        for bad in ["abc", "0", "", "-1"] {
            let mut results: Vec<(&str, (StatusCode, Json<Value>))> = Vec::new();
            results.push((
                "set_priority",
                set_priority(State(cov_state()), Json(SetPriorityRequest { handle: h(bad), priority: 1 })).await,
            ));
            results.push((
                "pin_session",
                pin_session(
                    State(cov_state()),
                    Json(PinSessionRequest { handle: h(bad), ttl_ms: None, pin_mode: None }),
                )
                .await,
            ));
            results.push((
                "demote_session",
                demote_session(State(cov_state()), Json(HandleOnlyRequest { handle: h(bad) })).await,
            ));
            results.push((
                "release_session",
                release_session(State(cov_state()), Json(HandleOnlyRequest { handle: h(bad) })).await,
            ));
            for (name, (status, Json(body))) in results {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{name} handle {bad:?}");
                assert_eq!(body["error"], MALFORMED, "{name} handle {bad:?}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn pin_session_with_device_only_mode_and_ttl_reaches_dispatch() {
        let (status, Json(body)) = pin_session(
            State(cov_state()),
            Json(PinSessionRequest {
                handle: h("12"),
                ttl_ms: Some(5),
                pin_mode: Some(h("device_only")),
            }),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"], NOT_LOADED);

        let (status2, Json(body2)) = pin_session(
            State(cov_state()),
            Json(PinSessionRequest {
                handle: h("12"),
                ttl_ms: Some(5),
                pin_mode: Some(h("fast_hierarchy")),
            }),
        )
        .await;
        assert_eq!(status2, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body2["error"], NOT_LOADED);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn status_for_outcome_maps_known_outcomes_table() {
        let cases: &[(&str, StatusCode)] = &[
            ("opened", StatusCode::OK),
            ("registry_saturated", StatusCode::SERVICE_UNAVAILABLE),
            ("no_radix", StatusCode::SERVICE_UNAVAILABLE),
            ("ok", StatusCode::OK),
            ("not_found", StatusCode::NOT_FOUND),
            ("pinned", StatusCode::OK),
            ("over_budget", StatusCode::CONFLICT),
            ("missing_ttl", StatusCode::CONFLICT),
            ("removed", StatusCode::OK),
            ("marked_pending_cleanup", StatusCode::OK),
            ("closed_no_radix", StatusCode::OK),
            ("unknown_verb", StatusCode::INTERNAL_SERVER_ERROR),
            ("", StatusCode::OK),
        ];
        for (outcome, expected) in cases {
            assert_eq!(status_for_outcome(outcome), *expected, "outcome {outcome:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_handle_trims_and_rejects_zero_table() {
        let cases: &[(&str, Option<u64>)] = &[
            ("0", None),
            ("  0 ", None),
            ("", None),
            ("abc", None),
            ("-1", None),
            ("1.5", None),
            ("18446744073709551616", None),
            ("1", Some(1)),
            ("\t42\n", Some(42)),
            ("18446744073709551615", Some(u64::MAX)),
        ];
        for (input, expected) in cases {
            assert_eq!(parse_handle(input), *expected, "input {input:?}");
        }
        let (status, Json(body)) = malformed_handle();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], MALFORMED);
    }
}
