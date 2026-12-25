// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the C6 cache-session admin HTTP endpoints
//! (`docs/architecture/session-aware-cache-lifecycle.md`).
//!
//! Gated on `sycl + http`, same as `mock_engine_test.rs` / `cors_test.rs`.
//! `AppState.engine_root` cannot be populated with a real `EngineRootRef` in
//! this test binary (it is a loaded-DLL vtable reference, not something a
//! plain unit test can construct without a real `laiath_engine.dll` —
//! mirrors every other existing `laiath-api` test file's `engine_root: None`
//! convention; no existing test in this crate drives a real ABI call
//! through a test double). With `engine_root: None`, every handler takes
//! the "engine not loaded" branch (503) before ever touching the ABI, so
//! these tests cover: routing, request-body parsing (including the
//! malformed-handle 4xx path, which never reaches `engine_root` at all),
//! and the non-CORS mutation-route posture.
//!
//! `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: admin-surface
//! routing/parsing has no workload coupling — `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`
//! §P1 exemption.

#![cfg(all(feature = "sycl", feature = "http"))]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt; // for `oneshot`

use laiath_api::server::build_router_with_cors;
use laiath_api::state::AppState;

fn test_state() -> AppState {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, OnceLock};

    AppState {
        engine: Arc::new(OnceLock::new()),
        ready: Arc::new(AtomicBool::new(false)),
        default_max_tokens: 256,
        max_ctx: 4096,
        default_system: Arc::new("You are a helpful assistant.".to_string()),
        model_aliases: Arc::new(HashMap::new()),
        virtual_profiles: Arc::new(HashMap::new()),
        metrics: Arc::new(laiath_api::metrics::ServerMetrics::new(None)),
        engine_root: None,
        shutdown: Arc::new(tokio::sync::Notify::new()),
        request_log: None,
        response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
        decisions: Arc::new(laiath_api::decisions::config::DecisionsGate::Unavailable("test".into())),
        model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
    }
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(body).unwrap()))
        .unwrap()
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

// ===========================================================================
// engine_root: None -> every verb reports "engine not loaded" (503), never
// a panic, since no DLL is loaded in this test binary.
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_open_session_503_when_engine_not_loaded() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"priority": 0});
    let resp = app.oneshot(post_json("/v1/admin/cache/open_session", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let j = body_json(resp).await;
    assert!(j.get("error").is_some(), "expected an error field, got: {j}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_set_priority_503_when_engine_not_loaded() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "7", "priority": 5});
    let resp = app.oneshot(post_json("/v1/admin/cache/set_priority", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_pin_session_503_when_engine_not_loaded() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "7"});
    let resp = app.oneshot(post_json("/v1/admin/cache/pin", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

// docs/architecture/adr-pin-device-only.md §6 / audit gap G-5 (extended):
// `pin_mode` is a new, `#[serde(default)]` field on `PinSessionRequest`
// (`handlers/cache_session.rs`) — this proves it parses successfully
// (503 "engine not loaded", NOT 400 "malformed request") for both the
// recognized value and an unrecognized one, which per that handler's own
// documented contract (`cache_session.rs`: unrecognized/omitted ->
// `fast_hierarchy`) must NOT be rejected. `engine_root: None` in this test
// binary (see file header) means this cannot observe `device_only`
// actually reaching the ABI dispatch — that is covered at the
// `laiath-engine` layer by `cache_session_verbs::tests::
// pin_session_device_only_pins_every_path_hard`, and at the ABI layer by
// `cache_control_v022.rs::pin_session_variant_device_only_round_trips`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_pin_session_device_only_mode_503_when_engine_not_loaded() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "7", "pin_mode": "device_only"});
    let resp = app.oneshot(post_json("/v1/admin/cache/pin", &body)).await.unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "pin_mode: device_only must parse (503 not 400) even with no engine loaded"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_pin_session_unrecognized_pin_mode_503_not_400() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "7", "pin_mode": "not_a_real_mode"});
    let resp = app.oneshot(post_json("/v1/admin/cache/pin", &body)).await.unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "an unrecognized pin_mode value must fall back to fast_hierarchy, not be rejected"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_demote_session_503_when_engine_not_loaded() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "7"});
    let resp = app.oneshot(post_json("/v1/admin/cache/demote", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_release_session_503_when_engine_not_loaded() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "7"});
    let resp = app.oneshot(post_json("/v1/admin/cache/release", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

// ===========================================================================
// Malformed handle -> 400, never a panic. Handled entirely at the api layer
// (parse_handle), before engine_root is even consulted.
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_set_priority_malformed_handle_returns_400() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "not-a-number", "priority": 1});
    let resp = app.oneshot(post_json("/v1/admin/cache/set_priority", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_pin_session_malformed_handle_returns_400() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "-1"});
    let resp = app.oneshot(post_json("/v1/admin/cache/pin", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_demote_session_malformed_handle_returns_400() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": "12abc"});
    let resp = app.oneshot(post_json("/v1/admin/cache/demote", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_release_session_malformed_handle_returns_400() {
    let app = build_router_with_cors(test_state(), "*");
    let body = json!({"handle": ""});
    let resp = app.oneshot(post_json("/v1/admin/cache/release", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

// ===========================================================================
// Non-CORS mutation posture: all five routes must NOT receive
// Access-Control-Allow-Origin, mirroring `cors_test.rs`'s
// `test_cors_post_chat_no_cors_headers` for the existing mutation routes.
// ===========================================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_cache_session_routes_have_no_cors_headers() {
    let routes: &[(&str, Value)] = &[
        ("/v1/admin/cache/open_session", json!({"priority": 0})),
        ("/v1/admin/cache/set_priority", json!({"handle": "1", "priority": 1})),
        ("/v1/admin/cache/pin", json!({"handle": "1"})),
        ("/v1/admin/cache/demote", json!({"handle": "1"})),
        ("/v1/admin/cache/release", json!({"handle": "1"})),
    ];
    for (uri, body) in routes {
        let app = build_router_with_cors(test_state(), "*");
        let mut req = post_json(uri, body);
        req.headers_mut().insert(
            "origin",
            axum::http::HeaderValue::from_static("http://example.com"),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "{uri} must refuse a browser Origin on an admin route"
        );
        let acao = resp.headers().get("access-control-allow-origin");
        assert!(
            acao.is_none(),
            "{uri} must NOT have Access-Control-Allow-Origin (mutation route), got: {acao:?}"
        );
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
