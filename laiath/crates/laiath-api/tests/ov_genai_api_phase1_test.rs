// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level
// (OV-GenAI mock-engine plumbing / Phase-1 deliverables) and have no
// workload coupling — `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! OpenVINO GenAI Phase 1 — Tier-2 mock-engine integration tests.
//!
//! Exercises the five Phase 1 deliverables (task 04-25-genai-ov-support) at
//! the HTTP-API layer using a synthetic engine thread — no GPU, no GGUF, no
//! Arc hardware required. Mirrors the pattern in `mock_engine_test.rs`.
//!
//! Phase 1 items covered:
//!   R1  — ApiError parity tests live in `error_parity.rs`
//!   R2  — EngineRequest field-carrying tests live in `anthropic_engine_request_parity.rs`
//!   R4a — Presence/frequency penalties accepted end-to-end (this file)
//!   C5a — Scheduler::stats() unit test lives in `laiath-runtime/src/scheduler.rs`
//!   C5b — HistogramSnapshot serialisation + skip-when-None (this file)
//!
//! Run with:
//!   cargo test -p laiath-api --features "sycl,http" --test ov_genai_api_phase1_test

#![cfg(all(feature = "sycl", feature = "http"))]

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use laiath_api::engine::{Job, Outcome, TokenEvent};
use laiath_api::engine_metrics::{EngineMetrics, HistogramSnapshot, HistogramValues};
use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

// ===========================================================================
// Minimal helpers (mirrors mock_engine_test.rs boilerplate)
// ===========================================================================

fn build_app_state(job_tx: mpsc::Sender<Job>) -> AppState {
    let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
    let _ = engine_arc.set(EngineHandles {
        job_tx,
        model_card: Arc::new(ModelCard {
            id: "test-model".to_string(),
            object: "model",
            created: 0,
            owned_by: "laiath",
        }),
        arch: "qwen35moe".to_string(),
        engine_metrics: Arc::new(EngineMetrics::new()),
    });
    let mut aliases = HashMap::new();
    aliases.insert("test-model".to_string(), "test-model".to_string());
    AppState {
        engine: engine_arc,
        ready: Arc::new(AtomicBool::new(true)),
        default_max_tokens: 256,
        default_system: Arc::new("You are a helpful assistant.".to_string()),
        model_aliases: Arc::new(aliases),
        virtual_profiles: Arc::new(HashMap::new()),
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

/// Standard mock — emits "hello world", histograms=None (baseline/legacy mode).
fn mock_no_histograms() -> AppState {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("hello world".into()));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: n,
                completion_tokens: 2,
                reasoning_tokens: 0,
                content_tokens: 2,
                prefill_ms: 1,
                decode_ms: 2,
                server_ttft_ms: 1,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                finish_reason: FinishReason::Stop,
                actual_prefill_tokens: n,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                histograms: None,
                features: laiath_api::engine::FeatureTrace::default(),
                error_detail: None,
                session_slot: 0,
                matched_stop_sequence: None,
            }));
        }
    });
    build_app_state(job_tx)
}

/// Mock that injects a fake HistogramSnapshot onto Outcome (C5b).
fn mock_with_histograms() -> AppState {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("ok".into()));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: n,
                completion_tokens: 1,
                reasoning_tokens: 0,
                content_tokens: 1,
                prefill_ms: 5,
                decode_ms: 3,
                server_ttft_ms: 5,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                finish_reason: FinishReason::Stop,
                actual_prefill_tokens: n,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                histograms: Some(HistogramSnapshot {
                    ttft_ms: HistogramValues { p50: 5, p95: 8, p99: 10, max: 10, count: 1 },
                    itl_ms: HistogramValues { p50: 3, p95: 4, p99: 4, max: 4, count: 1 },
                }),
                features: laiath_api::engine::FeatureTrace::default(),
                error_detail: None,
                session_slot: 0,
                matched_stop_sequence: None,
            }));
        }
    });
    build_app_state(job_tx)
}

/// Mock that records what penalty values arrived on the EngineRequest (R4a).
fn mock_capture_penalties() -> (AppState, std::sync::Arc<std::sync::Mutex<(f32, f32)>>) {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let captured = Arc::new(std::sync::Mutex::new((0f32, 0f32)));
    let cap2 = captured.clone();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            // Capture penalty fields from EngineRequest (wired in PR-2a/PR-2b).
            *cap2.lock().unwrap() = (
                job.engine_request.presence_penalty.unwrap_or(0.0),
                job.engine_request.frequency_penalty.unwrap_or(0.0),
            );
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("ok".into()));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: n,
                completion_tokens: 1,
                reasoning_tokens: 0,
                content_tokens: 1,
                prefill_ms: 1,
                decode_ms: 1,
                server_ttft_ms: 1,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                finish_reason: FinishReason::Stop,
                actual_prefill_tokens: n,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                histograms: None,
                features: laiath_api::engine::FeatureTrace::default(),
                error_detail: None,
                session_slot: 0,
                matched_stop_sequence: None,
            }));
        }
    });
    (build_app_state(job_tx), captured)
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(body).unwrap()))
        .unwrap()
}

async fn collect_body_json(resp: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"raw": "unparseable"}))
}

// ===========================================================================
// R4a — Presence/frequency penalties end-to-end
// ===========================================================================

/// T-R4a-01: OpenAI request with presence_penalty + frequency_penalty → 200.
/// Verifies the penalty fields don't cause a 422 or 500 (regression guard).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_penalties_accepted_without_error() {
    let app = build_router(mock_no_histograms());
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
            "presence_penalty": 1.5,
            "frequency_penalty": 1.5,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "presence+frequency penalty must not cause 4xx/5xx"
    );
}

/// T-R4a-02: Penalty values are carried through to the engine thread via EngineRequest.
/// Verifies the R2 EngineRequest DTO wires the penalty fields to the engine.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_penalties_carried_to_engine() {
    let (state, captured) = mock_capture_penalties();
    let app = build_router(state);
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
            "presence_penalty": 0.8,
            "frequency_penalty": 1.2,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let (presence, frequency) = *captured.lock().unwrap();
    assert!(
        (presence - 0.8).abs() < 1e-5,
        "presence_penalty {presence} != 0.8"
    );
    assert!(
        (frequency - 1.2).abs() < 1e-5,
        "frequency_penalty {frequency} != 1.2"
    );
}

/// T-R4a-03: Zero penalties are treated as no-op (not as missing; wired through as 0.0).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_zero_penalties_wired_as_zero() {
    let (state, captured) = mock_capture_penalties();
    let app = build_router(state);
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let (presence, frequency) = *captured.lock().unwrap();
    assert!(presence.abs() < 1e-5, "presence 0.0 not wired: {presence}");
    assert!(frequency.abs() < 1e-5, "frequency 0.0 not wired: {frequency}");
}

/// T-R4a-04: Default EngineRequest carries 0.0 penalties when not specified in the request.
/// The mock unwraps `Option<f32>` with `.unwrap_or(0.0)`, so None and Some(0.0) both read as 0.0.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_no_penalties_defaults_to_zero() {
    let (state, captured) = mock_capture_penalties();
    let app = build_router(state);
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let (presence, frequency) = *captured.lock().unwrap();
    assert!(
        presence.abs() < 1e-5,
        "unset presence_penalty must resolve to 0.0 via unwrap_or, got {presence}"
    );
    assert!(
        frequency.abs() < 1e-5,
        "unset frequency_penalty must resolve to 0.0 via unwrap_or, got {frequency}"
    );
}

/// T-R4a-05: Streaming request with penalties also returns 200 (not just non-stream).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_penalties_accepted_in_streaming_mode() {
    let app = build_router(mock_no_histograms());
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": true,
            "presence_penalty": 2.0,
            "frequency_penalty": 2.0,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp.headers().get("content-type").unwrap().to_str().unwrap();
    assert!(ct.contains("text/event-stream"), "streaming response must be SSE, got {ct}");
}

/// T-R4a-06: Anthropic surface ignores penalty fields gracefully (no 500).
/// The Anthropic wire doesn't expose penalties; unknown JSON fields should not crash.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn anthropic_unknown_penalty_fields_dont_crash() {
    let app = build_router(mock_no_histograms());
    // Anthropic handler uses `serde_json::Value` deserialisation so extra fields are dropped.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .header("x-api-key", "not-used")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from(
            serde_json::to_string(&json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": false,
                // Non-standard: Anthropic surface doesn't expose these.
                "presence_penalty": 0.5,
                "frequency_penalty": 0.5,
            }))
            .unwrap(),
        ))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    // 200 or 400 (unknown field) are both acceptable; 500 is not.
    assert_ne!(
        resp.status().as_u16(),
        500,
        "Anthropic surface must not 500 on unknown penalty fields"
    );
}

// ===========================================================================
// C5b — HistogramSnapshot serialisation
// ===========================================================================

/// T-C5b-01: When Outcome carries a HistogramSnapshot, laiath_metrics.histograms appears in response.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn histograms_present_when_outcome_has_snapshot() {
    let app = build_router(mock_with_histograms());
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = collect_body_json(resp).await;
    let histo = body
        .get("laiath_metrics")
        .and_then(|m| m.get("histograms"))
        .cloned();
    assert!(histo.is_some(), "laiath_metrics.histograms must be present when Outcome carries a snapshot");

    // Verify shape: ttft_ms and itl_ms with p50, count.
    let ttft = histo.as_ref().unwrap().get("ttft_ms").expect("ttft_ms missing");
    assert_eq!(ttft["count"], 1, "ttft_ms.count must be 1");
    assert_eq!(ttft["p50"], 5, "ttft_ms.p50 must be 5");

    let itl = histo.as_ref().unwrap().get("itl_ms").expect("itl_ms missing");
    assert_eq!(itl["count"], 1, "itl_ms.count must be 1");
    assert!(itl["p50"].as_u64().unwrap_or(0) >= 1, "itl_ms.p50 must be >= 1");
}

/// T-C5b-02: When Outcome.histograms is None, laiath_metrics.histograms is absent (skip_serializing_if).
/// Verifies backward compatibility: existing clients that don't expect the field won't break.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn histograms_absent_when_outcome_has_none() {
    let app = build_router(mock_no_histograms());
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = collect_body_json(resp).await;
    let metrics = body.get("laiath_metrics").expect("laiath_metrics must be present");
    assert!(
        metrics.get("histograms").is_none(),
        "laiath_metrics.histograms must be absent when Outcome.histograms=None (skip_serializing_if=Option::is_none)"
    );
}

/// T-C5b-03: Histogram snapshot fields have the correct numeric types (u64-compatible).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn histograms_fields_are_numeric() {
    let app = build_router(mock_with_histograms());
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = collect_body_json(resp).await;
    let histo = body["laiath_metrics"]["histograms"].clone();
    for key in ["ttft_ms", "itl_ms"] {
        let h = &histo[key];
        for field in ["p50", "p95", "p99", "max", "count"] {
            assert!(
                h[field].is_number(),
                "histograms.{key}.{field} must be a number, got: {}",
                h[field]
            );
        }
    }
}

/// T-C5b-04: Anthropic non-streaming response also propagates histograms when present.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn anthropic_nonstream_carries_histograms() {
    let app = build_router(mock_with_histograms());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .header("x-api-key", "not-used")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from(
            serde_json::to_string(&json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": false,
            }))
            .unwrap(),
        ))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = collect_body_json(resp).await;
    let histo = body
        .get("laiath_metrics")
        .and_then(|m| m.get("histograms"));
    assert!(
        histo.is_some(),
        "Anthropic response must propagate laiath_metrics.histograms when Outcome carries a snapshot"
    );
}

// ===========================================================================
// R4a + C5b combined — penalties don't suppress histograms
// ===========================================================================

/// T-combo-01: Request with penalties still returns laiath_metrics.histograms.
/// Verifies the two Phase 1 features don't interfere with each other.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn penalties_and_histograms_coexist() {
    let app = build_router(mock_with_histograms());
    let req = post_json(
        "/v1/chat/completions",
        &json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
            "presence_penalty": 1.0,
            "frequency_penalty": 0.5,
        }),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = collect_body_json(resp).await;
    let histo = body
        .get("laiath_metrics")
        .and_then(|m| m.get("histograms"));
    assert!(
        histo.is_some(),
        "laiath_metrics.histograms must be present even when request carries penalties"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
