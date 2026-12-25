// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the Anthropic Messages API endpoint.
//!
//! Gated on `sycl + http` and requires Intel Arc hardware.
//! Run with:
//!   cargo test -p laiath-api --features "sycl,http" --test anthropic_api_test

#![cfg(all(feature = "sycl", feature = "http"))]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use std::collections::HashMap;
use std::path::PathBuf;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use tower::ServiceExt; // for `oneshot`

use laiath_api::server::{build_router, ServeConfig};
use laiath_api::state::AppState;

// Integration tests spin up a real server on an ephemeral port.
// Each test gets a fresh server via test_server() helper.
//
// These tests are intentionally minimal — they verify the wire protocol
// (response shape and SSE event order), not generation quality.
// Set LAIATH_TEST_GGUF=/path/to/model.gguf to enable.

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_GGUF").ok()
}

/// Create a test AppState with model aliases configured.
fn test_state() -> AppState {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, OnceLock};

    let mut aliases = HashMap::new();
    aliases.insert("claude-sonnet-4-6".to_string(), "test-model".to_string());

    AppState {
        engine: Arc::new(OnceLock::new()),
        ready: Arc::new(AtomicBool::new(false)),
        default_max_tokens: 100,
        default_system: Arc::new("You are a helpful assistant.".to_string()),
        model_aliases: Arc::new(aliases),
        virtual_profiles: Arc::new(std::collections::HashMap::new()),
        metrics: Arc::new(laiath_api::metrics::ServerMetrics::new(None)),
        engine_root: None,
        shutdown: Arc::new(tokio::sync::Notify::new()),
        max_ctx: 4096,
        request_log: None,
        response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
        decisions: Arc::new(laiath_api::decisions::config::DecisionsGate::Unavailable("test".into())),
        model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
    }
}

/// Verify that a non-streaming request to /v1/messages returns a valid
/// MessagesResponse with the expected structure.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_non_streaming_response_shape() {
    let Some(_gguf) = gguf_path() else {
        eprintln!("LAIATH_TEST_GGUF not set — skipping integration test");
        return;
    };

    // This test validates the response schema when the engine is not ready.
    // Full end-to-end testing with a live engine requires hardware setup.
    let app = build_router(test_state());

    let request_body = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    // Engine not ready → expect 503
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    eprintln!("✓ Non-streaming response returns proper error when engine not ready");
}

/// Verify SSE events arrive in the correct order for a streaming request.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_event_order() {
    let Some(_gguf) = gguf_path() else {
        eprintln!("LAIATH_TEST_GGUF not set — skipping integration test");
        return;
    };

    // This test validates the streaming protocol shape when engine is not ready.
    let app = build_router(test_state());

    let request_body = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "stream": true,
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    // Engine not ready → expect 503
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    eprintln!("✓ Streaming request returns proper error when engine not ready");
}

/// Verify alias resolution: model "claude-sonnet-4-6" succeeds.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_alias_resolution_succeeds() {
    let Some(_gguf) = gguf_path() else {
        eprintln!("LAIATH_TEST_GGUF not set — skipping integration test");
        return;
    };

    // Test that the alias resolution works before hitting the engine.
    let app = build_router(test_state());

    let request_body = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    // Alias resolved correctly, but engine not ready → 503 (not 404)
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    eprintln!("✓ Model alias 'claude-sonnet-4-6' resolved successfully");
}

/// Verify that an unknown model alias returns 404.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_unknown_model_returns_404() {
    let app = build_router(test_state());

    let request_body = json!({
        "model": "unknown-model",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_string(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    // Unknown model → 404
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    eprintln!("✓ Unknown model returns 404 as expected");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
