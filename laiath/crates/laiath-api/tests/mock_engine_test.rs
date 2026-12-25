// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Mock-engine integration tests (Tier 1).
//!
//! Spins up a real Axum router backed by a synthetic engine thread that emits
//! pre-canned `TokenEvent`s without touching the GPU or loading a GGUF file.
//! Compiles and runs on any machine with the oneAPI SDK (satisfies the `sycl`
//! feature gate) but does NOT require Intel Arc hardware or a checkpoint.
//!
//! Run with:
//!   cargo test -p laiath-api --features "sycl,http" --test mock_engine_test
//!
//! `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: most tests in this file are framework-level mock-engine
//! plumbing (SSE event sequence/shape, headers, error envelopes, warnings, request
//! routing) and have no workload coupling — `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. Scenario-driven
//! tests (parallel tool calls, multi-turn tool chains, concurrent sessions) carry
//! explicit wl= lists (WL-04, WL-09).

#![cfg(all(feature = "sycl", feature = "http"))]

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt; // for `oneshot`

use laiath_api::engine::{Job, Outcome, TokenEvent};
use laiath_api::engine_metrics::EngineMetrics;
use laiath_api::protocol::openai::schema::{FinishReason, FunctionCallDelta, ModelCard, ToolCallDelta};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

// ===========================================================================
// Helpers
// ===========================================================================

/// Build an `AppState` whose engine slot is pre-populated with `job_tx`.
fn build_app_state(job_tx: mpsc::Sender<Job>) -> AppState {
    build_app_state_arch(job_tx, "qwen35moe")
}

fn build_app_state_arch(job_tx: mpsc::Sender<Job>, arch: &str) -> AppState {
    let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
    let _ = engine_arc.set(EngineHandles {
        job_tx,
        model_card: Arc::new(ModelCard {
            id: "test-model".to_string(),
            object: "model",
            created: 0,
            owned_by: "laiath",
        }),
        arch: arch.to_string(),
        engine_metrics: Arc::new(EngineMetrics::new()),
    });
    let mut aliases = HashMap::new();
    aliases.insert("claude-sonnet-4-6".to_string(), "test-model".to_string());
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

/// Standard mock: PrefillDone + "hello" + " world", Stop.
fn test_state() -> AppState {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("hello".into()));
            let _ = job.tok_tx.try_send(TokenEvent::Content(" world".into()));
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

/// Mock that emits FinishReason::Length (max_tokens hit).
fn test_state_finish_length() -> AppState {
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
                prefill_ms: 1,
                decode_ms: 1,
                server_ttft_ms: 1,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                finish_reason: FinishReason::Length,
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

/// Mock that emits Reasoning("I think") then Content("answer"), Stop.
fn test_state_with_reasoning() -> AppState {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Reasoning("I think".into()));
            let _ = job.tok_tx.try_send(TokenEvent::Content("answer".into()));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: n,
                completion_tokens: 2,
                reasoning_tokens: 1,
                content_tokens: 1,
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

/// Engine slot empty and ready=false — models/ready endpoints return 503.
fn test_state_not_ready() -> AppState {
    let mut aliases = HashMap::new();
    aliases.insert("claude-sonnet-4-6".to_string(), "test-model".to_string());
    AppState {
        engine: Arc::new(OnceLock::new()),
        ready: Arc::new(AtomicBool::new(false)),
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

async fn collect_body(resp: axum::response::Response) -> Vec<u8> {
    axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec()
}

/// Parse Anthropic SSE body into ordered (event_type, data_json) pairs.
/// Skips comment lines and events with non-JSON data (e.g. keep-alive).
fn parse_anthropic_sse(raw: &str) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut cur_data: Option<String> = None;
    for raw_line in raw.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(ev) = line.strip_prefix("event: ") {
            cur_event = Some(ev.to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            cur_data = Some(data.to_string());
        } else if line.is_empty() {
            if let (Some(ev), Some(data)) = (cur_event.take(), cur_data.take()) {
                if let Ok(v) = serde_json::from_str::<Value>(&data) {
                    out.push((ev, v));
                }
            }
            cur_event = None;
            cur_data = None;
        }
    }
    // Flush last event if file has no trailing blank line.
    if let (Some(ev), Some(data)) = (cur_event, cur_data) {
        if let Ok(v) = serde_json::from_str::<Value>(&data) {
            out.push((ev, v));
        }
    }
    out
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(body).unwrap()))
        .unwrap()
}

fn get_req(uri: &str) -> Request<Body> {
    Request::builder().method("GET").uri(uri).body(Body::empty()).unwrap()
}

// ===========================================================================
// Section 1: Utility endpoints — /health, /ready, /v1/models
// ===========================================================================

/// /health must return 200 "ok" regardless of engine state.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_health_always_200() {
    let app = build_router(test_state_not_ready());
    let resp = app.oneshot(get_req("/health")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = collect_body(resp).await;
    assert_eq!(body, b"ok");
    eprintln!("✓ /health returns 200 regardless of engine state");
}

/// /ready returns 200 with {ready:true, model:"test-model"} once loaded.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_ready_200_when_engine_loaded() {
    let app = build_router(test_state());
    let resp = app.oneshot(get_req("/ready")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(body["ready"], true);
    assert_eq!(body["model"], "test-model");
    eprintln!("✓ /ready returns 200 + model name when engine loaded");
}

/// /ready returns 503 with {ready:false} while the engine is still loading.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_ready_503_when_not_loaded() {
    let app = build_router(test_state_not_ready());
    let resp = app.oneshot(get_req("/ready")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(body["ready"], false);
    eprintln!("✓ /ready returns 503 while engine not loaded");
}

/// /v1/models returns the model card for the loaded model.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_models_returns_model_card() {
    let app = build_router(test_state());
    let resp = app.oneshot(get_req("/v1/models")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(body["object"], "list");
    let id = body["data"][0]["id"].as_str().unwrap();
    assert_eq!(id, "test-model");
    eprintln!("✓ /v1/models returns model card with id=test-model");
}

/// /v1/models and /v1/models/{id} advertise `capabilities.decisions` from the gate.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn models_lists_decisions_capability() {
    let app = build_router(test_state());
    let resp = app.oneshot(get_req("/v1/models")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(body["data"][0]["capabilities"]["decisions"], json!(false));

    let mut st = test_state();
    st.decisions = Arc::new(laiath_api::decisions::config::test_support::ready_gate());
    let app = build_router(st);
    let resp = app.clone().oneshot(get_req("/v1/models")).await.unwrap();
    let body: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(body["data"][0]["capabilities"]["decisions"], json!(true));
    let resp = app.oneshot(get_req("/v1/models/test-model")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(body["capabilities"]["decisions"], json!(true));
}

// ===========================================================================
// Section 2: /v1/messages non-streaming
// ===========================================================================

/// Happy path: 200 with "hello world" in content[0].text.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_non_streaming_returns_200_with_content() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "Say hello"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    let text = j["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("hello") && text.contains("world"),
        "expected 'hello world', got: {text:?}");
    eprintln!("✓ Non-streaming returns 200 with content");
}

/// Stop finish reason → stop_reason: "end_turn" in Anthropic wire.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_non_streaming_stop_reason_end_turn() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(j["stop_reason"], "end_turn");
    eprintln!("✓ FinishReason::Stop → stop_reason: end_turn");
}

/// FinishReason::Length → stop_reason: "max_tokens".
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_non_streaming_finish_length_maps_to_max_tokens() {
    let app = build_router(test_state_finish_length());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 5,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(j["stop_reason"], "max_tokens",
        "Length finish reason must map to max_tokens on the wire");
    eprintln!("✓ FinishReason::Length → stop_reason: max_tokens");
}

/// Reasoning tokens → content[0].type=="thinking", content[1].type=="text".
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_non_streaming_reasoning_block_before_text() {
    let app = build_router(test_state_with_reasoning());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 100,
        "messages": [{"role": "user", "content": "Think first"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    let content = j["content"].as_array().expect("content must be array");
    assert_eq!(content.len(), 2, "thinking + text = 2 blocks");
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "I think");
    assert_eq!(content[1]["type"], "text");
    assert_eq!(content[1]["text"], "answer");
    eprintln!("✓ Reasoning tokens produce thinking block before text block");
}

/// usage.input_tokens and output_tokens are set from the Outcome.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_non_streaming_usage_tokens_correct() {
    let app = build_router(test_state()); // 1 user msg → prompt_tokens=4, content_tokens=2
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    // input_tokens = prompt_tokens (4), output_tokens = content_tokens + reasoning_tokens (2+0)
    assert_eq!(j["usage"]["input_tokens"], 4u32);
    assert_eq!(j["usage"]["output_tokens"], 2u32);
    eprintln!("✓ usage.input_tokens=4, output_tokens=2");
}

// ===========================================================================
// Section 3: /v1/messages streaming
// ===========================================================================

/// Full SSE event sequence: message_start first, message_stop last,
/// content_block_delta in the middle.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_sse_event_sequence() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected text/event-stream, got: {ct:?}");

    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let events = parse_anthropic_sse(&raw);
    let types: Vec<&str> = events.iter().map(|(t, _)| t.as_str()).collect();

    assert_eq!(types.first().copied(), Some("message_start"),
        "first event must be message_start; got: {types:?}");
    assert_eq!(types.last().copied(), Some("message_stop"),
        "last event must be message_stop; got: {types:?}");
    assert!(types.contains(&"content_block_start"), "missing content_block_start: {types:?}");
    assert!(types.contains(&"content_block_delta"), "missing content_block_delta: {types:?}");
    assert!(types.contains(&"content_block_stop"),  "missing content_block_stop: {types:?}");
    assert!(types.contains(&"message_delta"),        "missing message_delta: {types:?}");
    eprintln!("✓ SSE event sequence correct: {types:?}");
}

/// RT2a: PrefillDone carries the real prompt_tokens into message_start.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_prefill_done_sets_input_tokens() {
    // Build a state that always sends PrefillDone{13} regardless of request.
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: 13 });
            let _ = job.tok_tx.try_send(TokenEvent::Content("hi".into()));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: 13, completion_tokens: 1,
                reasoning_tokens: 0, content_tokens: 1,
                prefill_ms: 1, decode_ms: 1, server_ttft_ms: 1,
                sys_decode_active_ms: 0, sys_decode_tokens: 0,
                finish_reason: FinishReason::Stop,
                actual_prefill_tokens: 13,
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
    let app = build_router(build_app_state(job_tx));

    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let events = parse_anthropic_sse(&raw);

    let (_, start_data) = events.iter()
        .find(|(t, _)| t == "message_start")
        .expect("message_start must be present");
    let input_tokens = start_data
        .pointer("/message/usage/input_tokens")
        .and_then(|v| v.as_u64())
        .expect("message.usage.input_tokens must be present");
    assert_eq!(input_tokens, 13,
        "input_tokens on message_start must reflect PrefillDone (RT2a)");
    eprintln!("✓ PrefillDone{{13}} → message_start.message.usage.input_tokens=13");
}

/// FinishReason::Length → message_delta.delta.stop_reason == "max_tokens".
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_finish_length_in_message_delta() {
    let app = build_router(test_state_finish_length());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 5, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let events = parse_anthropic_sse(&raw);

    let (_, delta_data) = events.iter()
        .find(|(t, _)| t == "message_delta")
        .expect("message_delta must be present");
    let stop_reason = delta_data
        .pointer("/delta/stop_reason")
        .and_then(|v| v.as_str())
        .expect("delta.stop_reason must be present");
    assert_eq!(stop_reason, "max_tokens",
        "Length finish reason must be max_tokens in streaming message_delta");
    eprintln!("✓ FinishReason::Length → streaming message_delta.delta.stop_reason=max_tokens");
}

/// Reasoning SSE block: thinking block at index 0, text block at index 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_reasoning_block_ordering() {
    let app = build_router(test_state_with_reasoning());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 100, "stream": true,
        "messages": [{"role": "user", "content": "Think"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let events = parse_anthropic_sse(&raw);

    let block_starts: Vec<&Value> = events.iter()
        .filter(|(t, _)| t == "content_block_start")
        .map(|(_, d)| d)
        .collect();
    assert_eq!(block_starts.len(), 2, "expected 2 content_block_start events (thinking + text)");

    let first_type = block_starts[0].pointer("/content_block/type").and_then(|v| v.as_str()).unwrap();
    let second_type = block_starts[1].pointer("/content_block/type").and_then(|v| v.as_str()).unwrap();
    assert_eq!(first_type, "thinking", "first block must be thinking");
    assert_eq!(second_type, "text",    "second block must be text");

    // thinking_delta must arrive before any text_delta
    let deltas: Vec<&str> = events.iter()
        .filter(|(t, _)| t == "content_block_delta")
        .filter_map(|(_, d)| d.pointer("/delta/type").and_then(|v| v.as_str()))
        .collect();
    let think_pos = deltas.iter().position(|&t| t == "thinking_delta").unwrap();
    let text_pos  = deltas.iter().position(|&t| t == "text_delta").unwrap();
    assert!(think_pos < text_pos,
        "thinking_delta must precede text_delta in stream; order: {deltas:?}");
    eprintln!("✓ Reasoning SSE: thinking block at index 0, text block at index 1");
}

/// message_stop is always the very last event in the stream.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_message_stop_is_last_event() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let events = parse_anthropic_sse(&raw);
    let last_type = events.last().map(|(t, _)| t.as_str()).unwrap_or("");
    assert_eq!(last_type, "message_stop",
        "last SSE event must be message_stop; got: {last_type:?}");
    eprintln!("✓ message_stop is always the last SSE event");
}

// ===========================================================================
// Section 4: /v1/messages — input validation
// ===========================================================================

/// Unknown model alias → 404 before the job reaches the engine.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_unknown_model_returns_404() {
    let app = build_router(test_state());
    let body = json!({
        "model": "no-such-model", "max_tokens": 10,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    eprintln!("✓ Unknown model alias returns 404");
}

/// Empty messages[] → 400 invalid_request_error.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_empty_messages_returns_4xx() {
    let app = build_router(test_state());
    let body = json!({"model": "claude-sonnet-4-6", "max_tokens": 10, "messages": []});
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert!(resp.status().is_client_error(),
        "expected 4xx for empty messages, got: {}", resp.status());
    eprintln!("✓ Empty messages array returns {} error", resp.status());
}

/// Two consecutive messages with the same role → 400 (RT3b: must alternate).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_consecutive_same_role_returns_400() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"}
        ]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST,
        "consecutive same-role messages must return 400 (RT3b)");
    eprintln!("✓ Consecutive same-role messages return 400");
}

/// role: "system" inside messages[] → 400 (RT3a: only user/assistant allowed).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_system_role_in_messages_returns_400() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 10,
        "messages": [{"role": "system", "content": "You are helpful"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST,
        "system role inside messages[] must return 400 (RT3a)");
    eprintln!("✓ system role inside messages[] returns 400");
}

// ===========================================================================
// Section 5: /v1/chat/completions (OpenAI surface)
// ===========================================================================
// NOTE: The chat handler checks req.model == engine.model_card.id directly
// (no alias table). Requests must use model: "test-model".

/// OpenAI non-streaming → 200 with choices[0].message.content.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_openai_non_streaming_returns_200() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(j["object"], "chat.completion");
    assert_eq!(j["model"], "test-model");
    let content = j["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(content.contains("hello") && content.contains("world"),
        "expected 'hello world' in content, got: {content:?}");
    assert_eq!(j["choices"][0]["finish_reason"], "stop");
    eprintln!("✓ OpenAI non-streaming returns 200 with content");
}

/// OpenAI streaming → 200, text/event-stream, ends with data: [DONE].
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_openai_streaming_ends_with_done() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected text/event-stream, got: {ct:?}");
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    assert!(raw.contains("data: [DONE]"),
        "OpenAI SSE stream must terminate with data: [DONE]");
    eprintln!("✓ OpenAI streaming ends with data: [DONE]");
}

/// Wrong model name on OpenAI surface → 404.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_openai_unknown_model_returns_404() {
    let app = build_router(test_state());
    let body = json!({
        "model": "wrong-model", "max_tokens": 10,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    eprintln!("✓ OpenAI unknown model returns 404");
}

// ===========================================================================
// Section 6: Concurrency
// ===========================================================================

/// Two independent mock engines handle their requests simultaneously; both 200.
#[laiath_test_macros::laiath_test(
    wl="WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_two_concurrent_requests_both_complete() {
    let app1 = build_router(test_state());
    let app2 = build_router(test_state());

    let req1 = post_json("/v1/messages", &json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello"}]
    }));
    let req2 = post_json("/v1/messages", &json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "World"}]
    }));

    let (r1, r2) = tokio::join!(app1.oneshot(req1), app2.oneshot(req2));
    let r1 = r1.unwrap();
    let r2 = r2.unwrap();
    assert_eq!(r1.status(), StatusCode::OK, "request 1 must succeed");
    assert_eq!(r2.status(), StatusCode::OK, "request 2 must succeed");

    let j1: Value = serde_json::from_slice(&collect_body(r1).await).unwrap();
    let j2: Value = serde_json::from_slice(&collect_body(r2).await).unwrap();
    assert!(j1["content"][0]["text"].as_str().unwrap_or("").contains("hello"));
    assert!(j2["content"][0]["text"].as_str().unwrap_or("").contains("hello"));
    eprintln!("✓ Two concurrent mock engine requests both returned 200");
}

// ===========================================================================
// Section 7: Additional API surface — error format, alias, id field,
//            cross-protocol concurrency
// ===========================================================================

/// Concurrent OpenAI + Anthropic requests against the same engine thread.
/// Both must complete with 200 and return coherent content — no response mixing.
#[laiath_test_macros::laiath_test(
    wl="WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_concurrent_openai_and_anthropic_same_engine() {
    // Share one engine thread between both routers via cloned Sender.
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("shared".into()));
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

    let app_anth = build_router(build_app_state(job_tx.clone()));
    let app_oai  = build_router(build_app_state(job_tx));

    let req_anth = post_json("/v1/messages", &json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello Anthropic"}]
    }));
    let req_oai = post_json("/v1/chat/completions", &json!({
        "model": "test-model", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello OpenAI"}]
    }));

    let (r_anth, r_oai) = tokio::join!(app_anth.oneshot(req_anth), app_oai.oneshot(req_oai));
    let r_anth = r_anth.unwrap();
    let r_oai  = r_oai.unwrap();

    assert_eq!(r_anth.status(), StatusCode::OK, "Anthropic request must succeed");
    assert_eq!(r_oai.status(),  StatusCode::OK, "OpenAI request must succeed");

    let j_anth: Value = serde_json::from_slice(&collect_body(r_anth).await).unwrap();
    let j_oai:  Value = serde_json::from_slice(&collect_body(r_oai).await).unwrap();

    // Each response has the expected top-level shape — no mixing.
    assert_eq!(j_anth["type"], "message", "Anthropic response must have type: message");
    assert_eq!(j_oai["object"],  "chat.completion", "OpenAI response must have object: chat.completion");

    eprintln!("✓ Concurrent OpenAI + Anthropic requests complete without response mixing");
}

/// 4xx error responses from /v1/messages must be JSON with a top-level
/// `type: "error"` field — not empty bodies or plain text.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_error_response_is_valid_json_with_type_field() {
    let app = build_router(test_state());

    // Trigger a known validation error: empty messages array.
    let body = json!({"model": "claude-sonnet-4-6", "max_tokens": 10, "messages": []});
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();

    assert!(resp.status().is_client_error(), "expected 4xx status");

    let raw = collect_body(resp).await;
    let j: Value = serde_json::from_slice(&raw)
        .unwrap_or_else(|_| panic!(
            "error body must be valid JSON, got: {:?}",
            String::from_utf8_lossy(&raw)
        ));

    assert_eq!(
        j["type"], "error",
        "error response must have top-level type=error; got: {j}"
    );
    assert!(
        j.pointer("/error/type").and_then(|v| v.as_str()).is_some(),
        "error.type must be present; got: {j}"
    );
    assert!(
        j.pointer("/error/message").and_then(|v| v.as_str()).is_some(),
        "error.message must be present; got: {j}"
    );

    eprintln!("✓ /v1/messages error response is JSON with type/error.type/error.message");
}

/// Using the alias "claude-sonnet-4-6" → the non-streaming response `model`
/// field must reflect the canonical model name ("test-model"), not the alias.
// R5.e — K-043 (no successor doc — issue #1192) §5 + ADR-ANTH-4: the wire echoes the client-requested id
// (alias), NOT the canonical backend id. Pre-task, this test asserted
// `"test-model"` — the handler was correct; the test was wrong.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_anthropic_alias_echoes_client_requested_model_in_nonstream_response() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6",   // alias
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();

    let model = j["model"].as_str().unwrap_or("");
    assert_eq!(
        model, "claude-sonnet-4-6",
        "response model must echo the client-requested id (K-043 (no successor doc — issue #1192) §5), got: {model:?}"
    );

    eprintln!("✓ Alias 'claude-sonnet-4-6' echoed verbatim on wire (K-043 (no successor doc — issue #1192) §5)");
}

/// Non-streaming /v1/messages response must include a non-empty `id` field.
/// The Anthropic wire protocol requires `id` on every Message object.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_anthropic_response_has_non_empty_id_field() {
    let app = build_router(test_state());
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();

    let id = j["id"].as_str().unwrap_or("");
    assert!(
        !id.is_empty(),
        "response must have a non-empty id field; got: {j}"
    );

    eprintln!("✓ Non-streaming /v1/messages response has non-empty id field: {id:?}");
}
// Section 8: SSE parity additions (plan.md §3.1 Tier-2 matrix)
// ===========================================================================

/// Stream a GET against /v1/messages with `stream=true` and return the raw
/// SSE bytes, the axum response headers, and parsed (event, data) pairs.
/// Shared helper for §8 tests so each test focuses on its assertion.
async fn stream_anthropic(
    app: axum::Router,
    body: &Value,
) -> (axum::http::HeaderMap, String, Vec<(String, Value)>) {
    let resp = app.oneshot(post_json("/v1/messages", body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let headers = resp.headers().clone();
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let events = parse_anthropic_sse(&raw);
    (headers, raw, events)
}

fn default_stream_body() -> Value {
    json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    })
}

// --- §3.1.1 — frame terminator `\n\n` + `event:` / `data:` shape ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_frame_terminator_and_shape() {
    // §3.1.1 — every event frame must end with a blank line (\n\n) and
    // carry both `event:` and `data:` lines.
    let (_, raw, events) =
        stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    assert!(!events.is_empty(), "must parse at least one event");
    // Blank-line separator between frames: presence of "\n\n" sequence.
    assert!(
        raw.contains("\n\n"),
        "SSE stream must use blank-line (\\n\\n) frame terminators"
    );
    // Every parsed event had a non-empty event type AND a JSON data payload.
    for (ev, data) in &events {
        assert!(!ev.is_empty(), "event name must not be empty");
        assert!(
            data.is_object() || data.is_array(),
            "data payload must be JSON structure"
        );
    }
}

// --- §3.1.2 — event types ⊆ allowed Anthropic set ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_event_types_are_allowed_subset() {
    // §3.1.2 — every event type is in the Anthropic Messages catalogue.
    let (_, _, events) = stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    const ALLOWED: &[&str] = &[
        "message_start",
        "ping",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
        "error",
    ];
    for (ev, _) in &events {
        assert!(
            ALLOWED.contains(&ev.as_str()),
            "event {ev:?} is not in the Anthropic allowed set"
        );
    }
}

// --- §3.1.4 — exactly one `ping` immediately after `message_start` ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_ping_follows_message_start_exactly_once() {
    // §3.1.4 — LAIATH deviation from Anthropic's periodic ping; we emit
    // exactly one ping immediately after message_start. This test is a
    // deviation-regression-guard (red-team C-02).
    let (_, _, events) = stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let pings: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(i, (t, _))| (t == "ping").then_some(i))
        .collect();
    assert_eq!(
        pings.len(),
        1,
        "expected exactly 1 ping, got {}",
        pings.len()
    );
    // ping must be at index 1 (right after message_start at 0).
    assert_eq!(events[0].0, "message_start");
    assert_eq!(pings[0], 1, "ping must immediately follow message_start");
}

// --- §3.1.5 — content_block_start(text) seeds text="" ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_content_block_start_text_seeds_empty_text() {
    // §3.1.5 — the content_block payload on a text block-start has
    // text="" (not missing, not null).
    let (_, _, events) = stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let (_, data) = events
        .iter()
        .find(|(t, d)| {
            t == "content_block_start"
                && d.pointer("/content_block/type").and_then(|v| v.as_str()) == Some("text")
        })
        .expect("must have a text content_block_start");
    let text = data
        .pointer("/content_block/text")
        .and_then(|v| v.as_str())
        .expect("text field must be present");
    assert_eq!(
        text, "",
        "content_block_start(text).text must seed to empty string"
    );
}

// --- §3.1.6 — content_block indices monotonic ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_content_block_indices_monotonic() {
    // §3.1.6 — every content_block_stop.index must have matched a prior
    // content_block_start.index, and indices increase monotonically.
    let (_, _, events) = stream_anthropic(
        build_router(test_state_with_reasoning()),
        &default_stream_body(),
    )
    .await;
    let mut open: Vec<u64> = Vec::new();
    let mut max_idx: Option<u64> = None;
    for (t, d) in &events {
        let idx = d.get("index").and_then(|v| v.as_u64());
        match t.as_str() {
            "content_block_start" => {
                let i = idx.expect("start has index");
                if let Some(m) = max_idx {
                    assert!(i >= m, "indices must be monotonic; got {i} after {m}");
                }
                max_idx = Some(i);
                open.push(i);
            }
            "content_block_stop" => {
                let i = idx.expect("stop has index");
                assert!(open.contains(&i), "stop.index={i} has no matching start");
                open.retain(|x| *x != i);
            }
            _ => {}
        }
    }
    assert!(open.is_empty(), "all opened blocks must be closed");
}

// --- §3.1.8 — signature_delta precedes content_block_stop(0); value literal ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_signature_delta_before_stop_and_literal() {
    // §3.1.8 / §4.3.a — when thinking is present, a signature_delta with
    // the literal `"laiath-unsigned"` precedes content_block_stop(0).
    let (_, _, events) = stream_anthropic(
        build_router(test_state_with_reasoning()),
        &default_stream_body(),
    )
    .await;
    let sig_pos = events
        .iter()
        .position(|(t, d)| {
            t == "content_block_delta"
                && d.pointer("/delta/type").and_then(|v| v.as_str()) == Some("signature_delta")
        })
        .expect("signature_delta must be present");
    let stop0_pos = events
        .iter()
        .position(|(t, d)| {
            t == "content_block_stop" && d.get("index").and_then(|v| v.as_u64()) == Some(0)
        })
        .expect("content_block_stop(0) must be present");
    assert!(
        sig_pos < stop0_pos,
        "signature_delta (pos {sig_pos}) must precede content_block_stop(0) (pos {stop0_pos})"
    );
    let sig_value = events[sig_pos]
        .1
        .pointer("/delta/signature")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert_eq!(
        sig_value, "laiath-unsigned",
        "LAIATH signature marker must be the unsigned literal"
    );
}

// --- §3.1.11 (P-3) — thinking-disabled: first block-start is text at index 0 ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_thinking_disabled_first_block_is_text_index_zero() {
    // §3.1.11 — request with no thinking config; the first
    // content_block_start must be a text block at index 0 (no thinking
    // index-0 shifts text to index 1).
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let (_, _, events) = stream_anthropic(build_router(test_state()), &body).await;
    let (_, data) = events
        .iter()
        .find(|(t, _)| t == "content_block_start")
        .expect("must have a content_block_start event");
    let idx = data.get("index").and_then(|v| v.as_u64()).unwrap();
    let typ = data
        .pointer("/content_block/type")
        .and_then(|v| v.as_str())
        .unwrap();
    assert_eq!(idx, 0, "thinking-disabled first block must be at index 0");
    assert_eq!(
        typ, "text",
        "thinking-disabled first block must be type=text"
    );
}

// --- §3.2a — join(text_deltas) == non-stream content text ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_assembled_text_equals_nonstream_text() {
    // §3.2a — deterministic mock emits "hello"+" world" on both paths;
    // the streaming text_deltas joined must equal the non-stream
    // content[0].text.
    let (_, _, events) = stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let joined: String = events
        .iter()
        .filter_map(|(t, d)| {
            if t != "content_block_delta" {
                return None;
            }
            if d.pointer("/delta/type").and_then(|v| v.as_str()) != Some("text_delta") {
                return None;
            }
            d.pointer("/delta/text")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .collect();
    // Non-stream request against a fresh state (each mock thread is 1-shot).
    let app2 = build_router(test_state());
    let nonstream_body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app2
        .oneshot(post_json("/v1/messages", &nonstream_body))
        .await
        .unwrap();
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    let nonstream_text = j["content"][0]["text"].as_str().unwrap_or("");
    assert_eq!(
        joined, nonstream_text,
        "stream text must equal non-stream text"
    );
}

// --- §3.2.4 — message_start.input_tokens tracks PrefillDone (parametric) ---
async fn prefill_case(n: u32) {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let _ = job
                .tok_tx
                .try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("x".into()));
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
    let app = build_router(build_app_state(job_tx));
    let (_, _, events) = stream_anthropic(app, &default_stream_body()).await;
    let (_, d) = events.iter().find(|(t, _)| t == "message_start").unwrap();
    let it = d
        .pointer("/message/usage/input_tokens")
        .and_then(|v| v.as_u64())
        .unwrap();
    assert_eq!(it, n as u64, "input_tokens must reflect PrefillDone({n})");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_input_tokens_parametric_zero() {
    prefill_case(0).await;
}
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_input_tokens_parametric_one() {
    prefill_case(1).await;
}
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_input_tokens_parametric_seventeen() {
    prefill_case(17).await;
}
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_input_tokens_parametric_large() {
    prefill_case(8192).await;
}

// --- §3.2.5 — message_delta.usage.output_tokens == content + reasoning ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_message_delta_output_tokens_sum() {
    // §3.2.5 — reasoning(1) + content(1) = output_tokens 2
    let (_, _, events) = stream_anthropic(
        build_router(test_state_with_reasoning()),
        &default_stream_body(),
    )
    .await;
    let (_, d) = events.iter().find(|(t, _)| t == "message_delta").unwrap();
    let out = d
        .pointer("/usage/output_tokens")
        .and_then(|v| v.as_u64())
        .unwrap();
    assert_eq!(out, 2, "output_tokens must sum content+reasoning");
}

// --- §3.2.6 / §4.3.b — laiath_metrics sibling of usage on message_delta ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_message_delta_laiath_metrics_sibling_of_usage() {
    // §3.2.6 / §4.3.b — deviation-regression-guard. laiath_metrics must
    // be a top-level sibling of usage, never nested inside it.
    let (_, _, events) = stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let (_, d) = events.iter().find(|(t, _)| t == "message_delta").unwrap();
    let obj = d.as_object().unwrap();
    assert!(obj.contains_key("usage"));
    assert!(obj.contains_key("laiath_metrics"));
    let usage = obj.get("usage").unwrap().as_object().unwrap();
    assert!(
        !usage.contains_key("prefill_ms"),
        "laiath_metrics must NOT be nested inside usage"
    );
    assert!(!usage.contains_key("laiath_metrics"));
}

// --- §3.4.8c — engine error mid-stream → error event; no message_stop after ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_engine_error_midstream_emits_error_event() {
    // §3.4.8c — when done_rx resolves with Err after some content, we
    // emit `event: error` and must not emit `message_stop` after it.
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let _ = job
                .tok_tx
                .try_send(TokenEvent::PrefillDone { prompt_tokens: 3 });
            let _ = job.tok_tx.try_send(TokenEvent::Content("partial".into()));
            drop(job.tok_tx); // close token stream
            let _ = job
                .done
                .send(Err(laiath_api::ApiError::bad_request("boom")));
        }
    });
    let app = build_router(build_app_state(job_tx));
    let (_, _, events) = stream_anthropic(app, &default_stream_body()).await;
    let err_pos = events
        .iter()
        .position(|(t, _)| t == "error")
        .expect("error event required");
    // No message_stop after the error event.
    assert!(
        events
            .iter()
            .skip(err_pos + 1)
            .all(|(t, _)| t != "message_stop"),
        "message_stop must not appear after an error event"
    );
}

// --- §3.4.8d (P-4) — engine error BEFORE PrefillDone → bounded-time error ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_engine_error_before_prefill_done_bounded_error() {
    // §3.4.8d — engine fails before PrefillDone arrives. Handler must
    // emit a well-formed stream within a bounded time (not hang).
    // Because streaming_response falls back to emitting message_start
    // with input_tokens=0 on first Content/end-of-stream, the concrete
    // wire here is: message_start(0) → content_block_start/stop → error.
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            // Close stream WITHOUT a PrefillDone.
            drop(job.tok_tx);
            let _ = job
                .done
                .send(Err(laiath_api::ApiError::bad_request("prefill-fail")));
        }
    });
    let app = build_router(build_app_state(job_tx));
    let body = default_stream_body();
    let fut = stream_anthropic(app, &body);
    let (_, _, events) = tokio::time::timeout(std::time::Duration::from_secs(5), fut)
        .await
        .expect("stream must terminate within 5s, not hang");
    // Last event must be the error envelope — no message_stop.
    assert!(
        events.iter().any(|(t, _)| t == "error"),
        "error event required"
    );
    assert!(
        !events.iter().any(|(t, _)| t == "message_stop"),
        "no message_stop after prefill-time failure"
    );
}

// --- §3.4.9 — error envelope shape ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_error_envelope_shape() {
    // §3.4.9 — the error data payload must be {type:"error", error:{type,message}}
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let _ = job
                .tok_tx
                .try_send(TokenEvent::PrefillDone { prompt_tokens: 1 });
            let _ = job.tok_tx.try_send(TokenEvent::Content("x".into()));
            drop(job.tok_tx);
            let _ = job
                .done
                .send(Err(laiath_api::ApiError::bad_request("synthetic")));
        }
    });
    let app = build_router(build_app_state(job_tx));
    let (_, _, events) = stream_anthropic(app, &default_stream_body()).await;
    let (_, d) = events
        .iter()
        .find(|(t, _)| t == "error")
        .expect("error event");
    assert_eq!(d.get("type").and_then(|v| v.as_str()), Some("error"));
    let et = d
        .pointer("/error/type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let em = d
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert!(!et.is_empty(), "error.type must be non-empty");
    assert!(!em.is_empty(), "error.message must be non-empty");
}

// --- §3.5.2 — N=4 concurrent streams: unique ids, no content leak ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_concurrent_streams_unique_ids_no_leak() {
    // §3.5.2 — each independent mock stream has a unique message.id.
    // (This uses per-stream app instances; cross-engine-thread leakage
    // is exercised by §3.5.3 in Section 7.)
    use std::collections::HashSet;
    let mut handles = Vec::new();
    for _ in 0..4 {
        let app = build_router(test_state());
        let body = default_stream_body();
        handles.push(tokio::spawn(async move {
            let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
            let raw = String::from_utf8(collect_body(resp).await).unwrap();
            let events = parse_anthropic_sse(&raw);
            let (_, d) = events
                .iter()
                .find(|(t, _)| t == "message_start")
                .unwrap()
                .clone();
            d.pointer("/message/id")
                .and_then(|v| v.as_str())
                .unwrap()
                .to_string()
        }));
    }
    let mut ids: HashSet<String> = HashSet::new();
    for h in handles {
        let id = h.await.unwrap();
        assert!(
            ids.insert(id.clone()),
            "duplicate message.id across streams: {id:?}"
        );
    }
    assert_eq!(ids.len(), 4);
}

// --- §3.6.1 — message_start.id uniqueness across two sequential requests ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_message_start_id_unique_across_sequential_requests() {
    // §3.6.1 — UUID uniqueness + shape across two sequential streams.
    let get_id = |app: axum::Router| async move {
        let (_, _, events) = stream_anthropic(app, &default_stream_body()).await;
        let (_, d) = events
            .iter()
            .find(|(t, _)| t == "message_start")
            .unwrap()
            .clone();
        d.pointer("/message/id")
            .and_then(|v| v.as_str())
            .unwrap()
            .to_string()
    };
    let id_a = get_id(build_router(test_state())).await;
    let id_b = get_id(build_router(test_state())).await;
    assert_ne!(id_a, id_b, "sequential streams must have unique ids");
    // UUID-simple form prefixed with "msg-": 32 hex chars.
    for id in [&id_a, &id_b] {
        assert!(id.starts_with("msg-"), "id must start with msg-: {id}");
        let hex = id.trim_start_matches("msg-");
        assert_eq!(
            hex.len(),
            32,
            "UUID-simple suffix must be 32 hex chars: {id}"
        );
        assert!(
            hex.chars().all(|c| c.is_ascii_hexdigit()),
            "must be hex: {id}"
        );
    }
}

// --- §3.7.1 — Content-Type: text/event-stream (extended) ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_content_type_is_event_stream() {
    // §3.7.1 — already covered in Section 3 for event sequence; this
    // test pins the assertion at the header level.
    let (headers, _, _) =
        stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ct.contains("text/event-stream"),
        "content-type must be text/event-stream, got: {ct:?}"
    );
}

// --- §3.7.2 — no Content-Length header on stream (chunked) ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_no_content_length_header() {
    // §3.7.2 — SSE responses are chunked / chunked-like; axum must not
    // set a Content-Length.
    let (headers, _, _) =
        stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    assert!(
        headers.get("content-length").is_none(),
        "SSE stream must not carry a Content-Length header"
    );
}

// --- §3.7.3 / §3.7.4 — R5.d SSE proxy-safe headers present ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_anthropic_has_cache_control_no_cache() {
    // §3.7.3 — R5.d: Cache-Control: no-cache header present on the
    // Anthropic streaming surface.
    let (headers, _, _) =
        stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let cc = headers
        .get("cache-control")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        cc.contains("no-cache"),
        "Cache-Control must contain no-cache, got: {cc:?}"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_anthropic_has_x_accel_buffering_no() {
    // §3.7.4 — R5.d: X-Accel-Buffering: no header present on the
    // Anthropic streaming surface.
    let (headers, _, _) =
        stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let xab = headers
        .get("x-accel-buffering")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert_eq!(xab, "no", "X-Accel-Buffering must be 'no', got: {xab:?}");
}

// --- §3.7.5 — OpenAI surface carries the same headers (symmetry) ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_openai_has_same_sse_headers() {
    // §3.7.5 — R5.d symmetry: the OpenAI /v1/chat/completions streaming
    // surface also carries Cache-Control: no-cache and X-Accel-Buffering: no.
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app
        .oneshot(post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let cc = resp
        .headers()
        .get("cache-control")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let xab = resp
        .headers()
        .get("x-accel-buffering")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        cc.contains("no-cache"),
        "OpenAI Cache-Control must have no-cache"
    );
    assert_eq!(xab, "no", "OpenAI X-Accel-Buffering must be 'no'");
}

// --- §4.1 — warning wire tests for each promoted code ---
//
// Each of these exercises a MessagesRequest containing ONLY the field
// under test. Most assert the resulting
// message_delta.laiath_metrics.warnings[] contains exactly the expected
// warning code; a few (`test_warnings_no_stop_sequences_ignored_on_wire`,
// and the image-block half of `test_warnings_image_input_ignored_on_wire`)
// instead assert a warning is correctly ABSENT, now that the corresponding
// server-side behavior no longer treats that field/block as ignored
// (issue #1100 gap #4; Phase 5a vision support).

async fn warnings_for_body(body: Value) -> Vec<(String, Value)> {
    let (_, _, events) = stream_anthropic(build_router(test_state()), &body).await;
    let (_, d) = events
        .iter()
        .find(|(t, _)| t == "message_delta")
        .unwrap()
        .clone();
    let arr = d
        .pointer("/laiath_metrics/warnings")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    arr.into_iter()
        .filter_map(|v| {
            let code = v.get("code").and_then(|c| c.as_str()).map(str::to_string)?;
            let val = v.get("value").cloned().unwrap_or(Value::Null);
            Some((code, val))
        })
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_warnings_stop_sequences_not_ignored_on_wire() {
    // §4.1.b originally asserted that a non-empty `stop_sequences[]`
    // produced a `stop_sequences_ignored` warning. Issue #1100 gap #4
    // (commit 4598225b1) made `stop_sequences[]` actually enforced
    // API-side, and explicitly retired that warning — the in-crate unit
    // test `test_collect_warnings_no_longer_emits_on_stop_sequences`
    // (src/protocol/anthropic/handler.rs) asserts it must NOT be emitted.
    // This wire-level test is flipped to match, so the two can no longer
    // contradict each other.
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}],
        "stop_sequences": ["STOP"]
    });
    let ws = warnings_for_body(body).await;
    assert!(
        !ws.iter().any(|(c, _)| c == "stop_sequences_ignored"),
        "stop_sequences is enforced now; the ignored-warning must not appear: {ws:?}"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_warnings_metadata_ignored_on_wire() {
    // §4.1.c — metadata non-empty produces warning.
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}],
        "metadata": {"user_id": "u1"}
    });
    let ws = warnings_for_body(body).await;
    assert!(
        ws.iter().any(|(c, _)| c == "metadata_ignored"),
        "got: {ws:?}"
    );
}


#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_warnings_cache_control_ignored_on_wire() {
    // §4.1.f — R5.b: a cache_control breakpoint that is NOT mapped onto the
    // prompt-offset hint produces cache_control_ignored. A cache_control on a
    // text block is now mapped (WP1c), so the breakpoint here sits on a
    // non-text (audio) block, which stays unmapped.
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "aGVsbG8="}, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Hi"}
            ]
        }]
    });
    let ws = warnings_for_body(body).await;
    assert!(
        ws.iter().any(|(c, _)| c == "cache_control_ignored"),
        "got: {ws:?}"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_warnings_image_input_ignored_on_wire() {
    // §4.1.g — R5.c: an unsupported media content block produces
    // image_input_ignored.
    //
    // This test used to send `{"type": "image", ...}`. Phase 5a made
    // Anthropic base64 `image` blocks a *supported* input (translated into
    // `ContentPart::Image`), and narrowed
    // `AnthropicContentBlock::is_image_or_audio` (see
    // `src/protocol/anthropic/schema.rs`, whose doc comment states
    // `"image"` is excluded) to `audio` / `image_url` / `input_audio`.
    // Sending `image` therefore asserted a warning prod deliberately
    // stopped emitting. Switched to `audio`, which is still in the
    // unsupported set, so the R5.c warning path keeps its coverage.
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "aGVsbG8="}},
                {"type": "text", "text": "describe it"}
            ]
        }]
    });
    let ws = warnings_for_body(body).await;
    assert!(
        ws.iter().any(|(c, _)| c == "image_input_ignored"),
        "got: {ws:?}"
    );
}

/// Companion to the test above: pins the Phase 5a contract that a base64
/// `type: "image"` block is genuinely PROCESSED, not soft-ignored. Without
/// this, narrowing `is_image_or_audio` back down would silently pass.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_warnings_base64_image_block_not_ignored_on_wire() {
    let body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 50, "stream": true,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}},
                {"type": "text", "text": "describe it"}
            ]
        }]
    });
    let ws = warnings_for_body(body).await;
    assert!(
        !ws.iter().any(|(c, _)| c == "image_input_ignored"),
        "base64 image blocks are supported (Phase 5a); must not warn: {ws:?}"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_warnings_empty_array_still_valid_shape() {
    // §3.2.6 / §4.1.i — a request with no warning-triggering fields
    // produces an empty warnings[] on the wire (or an omitted field).
    // Either form is acceptable — the constraint is just "not bogus data".
    let body = default_stream_body();
    let ws = warnings_for_body(body).await;
    assert!(
        ws.is_empty(),
        "clean request must produce zero warnings, got: {ws:?}"
    );
}

// --- §4.3.d-stream (P-1) — message_start.model echoes client-requested alias ---
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_streaming_message_start_model_echoes_client_alias() {
    // §4.3.d-stream — parallel to R5.e's non-stream fix. Anthropic wire
    // convention (K-043 (no successor doc — issue #1192) §5): message_start.message.model echoes the
    // client-requested id (alias), NOT the resolved backend id.
    let (_, _, events) = stream_anthropic(build_router(test_state()), &default_stream_body()).await;
    let (_, d) = events.iter().find(|(t, _)| t == "message_start").unwrap();
    let model = d
        .pointer("/message/model")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert_eq!(
        model, "claude-sonnet-4-6",
        "streaming message_start.model must echo the client-requested alias (K-043 (no successor doc — issue #1192) §5)"
    );
}

// ===========================================================================
// Slice-2: grammar-constrained request validation (HTTP 422 paths)
// ===========================================================================

/// `tool_choice={type:function,name:X}` where `X` not in `tools[]` → HTTP 422
/// with `error.code = "tool_not_found"`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn chat_completions_rejects_tool_not_found() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{
            "type": "function",
            "function": {"name": "other", "parameters": {"type":"object"}}
        }],
        "tool_choice": {"type": "function", "function": {"name": "absent"}}
    });
    let resp = app
        .oneshot(post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(
        v.pointer("/error/code").and_then(|x| x.as_str()),
        Some("tool_not_found")
    );
    assert_eq!(
        v.pointer("/error/type").and_then(|x| x.as_str()),
        Some("invalid_request_error")
    );
}

/// `tool_choice=required` AND `response_format:json_schema` → HTTP 422
/// with `error.code = "grammar_conflict"`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn chat_completions_rejects_grammar_conflict() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{
            "type": "function",
            "function": {"name": "f", "parameters": {"type":"object"}}
        }],
        "tool_choice": "required",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "thing",
                "schema": {"type": "object"}
            }
        }
    });
    let resp = app
        .oneshot(post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let v: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(
        v.pointer("/error/code").and_then(|x| x.as_str()),
        Some("grammar_conflict")
    );
}

/// `response_format:text` is benign (no grammar, no error) — the handler
/// accepts it and routes straight through to the mock engine, which emits
/// the usual `hello world` Content chunks.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn chat_completions_accepts_response_format_text() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "text"}
    });
    let resp = app
        .oneshot(post_json("/v1/chat/completions", &body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

// ===========================================================================
// Section N: WL-ID accuracy scenarios — S1 / S2 / S3 (`docs/harness/host-tracer-and-vtune-lite.md` §3 P0 gaps)
//
// These three tests close the gap identified in `docs/harness/host-tracer-and-vtune-lite.md`: S1/S2/S3 accuracy
// invariants must be exercised at the HTTP wire level, not only at the
// schema/parser layer (e2e_tool_call_scenarios.rs covers the latter).
//
// wl: WL-04/WL-09  stability: INVARIANT
// ===========================================================================

/// Minimal tools schema for requests that must trigger tool-call parsing.
fn weather_tools() -> serde_json::Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_temperature",
                "description": "Get temperature for a location",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }
        }
    ])
}

/// S1 — WL-04: Parallel tool calls at the HTTP wire level.
///
/// Mock engine emits two Qwen3-format XML tool call blocks as Content tokens.
/// The API handler must parse both through QwenXmlToolCallParser, assemble
/// them into choices[0].message.tool_calls, and report finish_reason="tool_calls".
///
/// Invariants (`docs/harness/host-tracer-and-vtune-lite.md` §2 P3 / Issue #54 §3.2 S1):
///  - Both tool calls present in non-streaming response
///  - Each arguments field is valid JSON (parseable with serde_json)
///  - IDs are distinct across tool calls
///  - finish_reason == "tool_calls"
///
/// wl: WL-04  tier: T1  class: C
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn wl04_s1_parallel_tool_calls_json_valid_distinct_ids() {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            // Emit two tool call deltas directly — the handler accumulates these
            // into choices[0].message.tool_calls without re-parsing XML.
            let _ = job.tok_tx.try_send(TokenEvent::ToolCall(ToolCallDelta {
                index: 0,
                id: Some("tc_s1_0001".to_string()),
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name: Some("get_weather".to_string()),
                    arguments: Some("{\"city\":\"Paris\"}".to_string()),
                }),
            }));
            let _ = job.tok_tx.try_send(TokenEvent::ToolCall(ToolCallDelta {
                index: 1,
                id: Some("tc_s1_0002".to_string()),
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name: Some("get_temperature".to_string()),
                    arguments: Some("{\"location\":\"London\"}".to_string()),
                }),
            }));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: n,
                completion_tokens: 4,
                reasoning_tokens: 0,
                content_tokens: 0,
                prefill_ms: 1,
                decode_ms: 2,
                server_ttft_ms: 1,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                finish_reason: FinishReason::ToolCalls,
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

    let app = build_router(build_app_state(job_tx));
    let body = json!({
        "model": "test-model",
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "What is the weather in Paris and the temperature in London?"}],
        "tools": weather_tools()
    });

    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();

    // finish_reason must be "tool_calls"
    let finish_reason = j["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert_eq!(
        finish_reason, "tool_calls",
        "S1: finish_reason must be tool_calls, got: {finish_reason:?}\nfull response: {j}"
    );

    // Both tool calls present
    let tool_calls = j["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap_or_else(|| panic!("S1: tool_calls must be an array\nfull response: {j}"));
    assert_eq!(
        tool_calls.len(), 2,
        "S1: expected 2 parallel tool calls, got {}\nfull response: {j}",
        tool_calls.len()
    );

    // IDs are distinct
    let id0 = tool_calls[0]["id"].as_str().unwrap_or("");
    let id1 = tool_calls[1]["id"].as_str().unwrap_or("");
    assert!(!id0.is_empty(), "S1: tool_calls[0].id must be non-empty");
    assert!(!id1.is_empty(), "S1: tool_calls[1].id must be non-empty");
    assert_ne!(id0, id1, "S1: tool call IDs must be distinct, both are: {id0:?}");

    // Arguments are valid JSON
    for (i, tc) in tool_calls.iter().enumerate() {
        let args_str = tc["function"]["arguments"].as_str()
            .unwrap_or_else(|| panic!("S1: tool_calls[{i}].function.arguments must be a string"));
        serde_json::from_str::<Value>(args_str)
            .unwrap_or_else(|e| panic!(
                "S1: tool_calls[{i}].function.arguments is not valid JSON: {e}\narguments: {args_str:?}"
            ));
    }

    // Function names correct
    let names: Vec<&str> = tool_calls.iter()
        .map(|tc| tc["function"]["name"].as_str().unwrap_or(""))
        .collect();
    assert!(names.contains(&"get_weather"),     "S1: get_weather must be present, got: {names:?}");
    assert!(names.contains(&"get_temperature"), "S1: get_temperature must be present, got: {names:?}");

    eprintln!("✓ S1 (WL-04): parallel tool calls — valid JSON args, distinct IDs, finish_reason=tool_calls");
}

/// S2 — WL-09: Concurrent session content isolation at the HTTP wire level.
///
/// Two requests are routed through a shared engine thread. Each job's tok_tx
/// channel is independent. The test verifies that each HTTP response receives
/// only the tokens emitted on its own tok_tx — not the other session's tokens.
///
/// The engine thread uses an atomic counter to assign "CONTENT_SESSION_A" to
/// the first job processed and "CONTENT_SESSION_B" to the second. After
/// tokio::join! completes both requests, the union of their response bodies
/// must contain exactly one of each marker — no content is duplicated or
/// swapped between responses.
///
/// Invariants (`docs/harness/host-tracer-and-vtune-lite.md` §2 P3 / Issue #54 §3.2 S2):
///  - Both sessions complete with 200
///  - The two responses carry distinct content (no mixing)
///  - Neither response contains the other session's content marker
///
/// wl: WL-09  tier: T1  class: C
#[laiath_test_macros::laiath_test(
    wl="WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn wl09_s2_concurrent_sessions_content_isolation() {
    use std::sync::atomic::{AtomicU32, Ordering};

    let counter = Arc::new(AtomicU32::new(0));
    let counter_clone = counter.clone();

    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let idx = counter_clone.fetch_add(1, Ordering::SeqCst);
            let n = job.engine_request.messages.len() as u32 * 4;
            // Assign a distinct marker per job so we can verify routing.
            let marker = if idx == 0 { "CONTENT_SESSION_A" } else { "CONTENT_SESSION_B" };
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content(marker.into()));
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

    // Two routers share one engine thread (cloned sender → same receiver).
    let app_a = build_router(build_app_state(job_tx.clone()));
    let app_b = build_router(build_app_state(job_tx));

    let req_a = post_json("/v1/chat/completions", &json!({
        "model": "test-model", "max_tokens": 50,
        "messages": [{"role": "user", "content": "session-a query"}]
    }));
    let req_b = post_json("/v1/chat/completions", &json!({
        "model": "test-model", "max_tokens": 50,
        "messages": [{"role": "user", "content": "session-b query"}]
    }));

    let (r_a, r_b) = tokio::join!(app_a.oneshot(req_a), app_b.oneshot(req_b));

    let j_a: Value = serde_json::from_slice(&collect_body(r_a.unwrap()).await).unwrap();
    let j_b: Value = serde_json::from_slice(&collect_body(r_b.unwrap()).await).unwrap();

    let content_a = j_a["choices"][0]["message"]["content"].as_str().unwrap_or("");
    let content_b = j_b["choices"][0]["message"]["content"].as_str().unwrap_or("");

    // Both responses must be non-empty
    assert!(!content_a.is_empty(), "S2: session A response must be non-empty");
    assert!(!content_b.is_empty(), "S2: session B response must be non-empty");

    // No mixing: the two contents must be different session markers
    assert_ne!(
        content_a, content_b,
        "S2: concurrent sessions must receive distinct responses, not the same content: {content_a:?}"
    );

    // Each response must contain exactly one session marker (not the other's)
    let both = [content_a, content_b];
    let has_a = both.iter().any(|c| c.contains("CONTENT_SESSION_A"));
    let has_b = both.iter().any(|c| c.contains("CONTENT_SESSION_B"));
    assert!(has_a, "S2: CONTENT_SESSION_A must appear in exactly one response");
    assert!(has_b, "S2: CONTENT_SESSION_B must appear in exactly one response");
    assert!(
        !content_a.contains("CONTENT_SESSION_A") || !content_a.contains("CONTENT_SESSION_B"),
        "S2: session A response must not contain both markers: {content_a:?}"
    );
    assert!(
        !content_b.contains("CONTENT_SESSION_A") || !content_b.contains("CONTENT_SESSION_B"),
        "S2: session B response must not contain both markers: {content_b:?}"
    );

    eprintln!("✓ S2 (WL-09): concurrent sessions — each HTTP connection receives only its own content");
}

/// S3 — WL-04: Multi-turn tool-call chain at the HTTP wire level.
///
/// Turn 1: single user message + tools schema → mock emits XML tool call →
///   response must have finish_reason="tool_calls" and a non-empty tool_calls array.
///
/// Turn 2: full conversation history (user + assistant-with-tool-calls +
///   role:tool result) → mock emits plain text continuation → response must
///   have finish_reason="stop" and non-empty content text (not another tool call).
///
/// The mock differentiates turns by message count: 1 message → turn 1
/// (emit tool call XML); more than 1 → turn 2+ (emit text continuation).
///
/// Invariants (`docs/harness/host-tracer-and-vtune-lite.md` §2 P3 / Issue #54 §3.2 S3):
///  - Turn 1 produces finish_reason="tool_calls" with a parseable tool call
///  - Turn 2 produces finish_reason="stop" with non-empty content text
///  - Turn 2 does NOT re-invoke a tool (no tool_calls in the response)
///
/// wl: WL-04  tier: T1  class: C
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn wl04_s3_multi_turn_tool_chain_continuation() {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            if job.engine_request.messages.len() == 1 {
                // Turn 1: emit a ToolCall delta + ToolCalls finish reason.
                let _ = job.tok_tx.try_send(TokenEvent::ToolCall(ToolCallDelta {
                    index: 0,
                    id: Some("tc_s3_0001".to_string()),
                    r#type: Some("function".to_string()),
                    function: Some(FunctionCallDelta {
                        name: Some("get_weather".to_string()),
                        arguments: Some("{\"city\":\"Paris\"}".to_string()),
                    }),
                }));
                let _ = job.done.send(Ok(Outcome {
                    prompt_tokens: n,
                    completion_tokens: 2,
                    reasoning_tokens: 0,
                    content_tokens: 0,
                    prefill_ms: 1,
                    decode_ms: 2,
                    server_ttft_ms: 1,
                    sys_decode_active_ms: 0,
                    sys_decode_tokens: 0,
                    finish_reason: FinishReason::ToolCalls,
                    actual_prefill_tokens: n,
                    cache_efficiency: 0.0,
                    expert_cache_hit_rate: 0.0,
                    histograms: None,
                    features: laiath_api::engine::FeatureTrace::default(),
                    error_detail: None,
                    session_slot: 0,
                    matched_stop_sequence: None,
                }));
            } else {
                // Turn 2+: tool result received — emit text continuation.
                let _ = job.tok_tx.try_send(TokenEvent::Content(
                    "The weather in Paris is sunny and 22°C.".into(),
                ));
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
        }
    });

    // --- Turn 1: user asks → must produce tool call ---
    let app1 = build_router(build_app_state(job_tx.clone()));
    let body1 = json!({
        "model": "test-model",
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }])
    });
    let resp1 = app1.oneshot(post_json("/v1/chat/completions", &body1)).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    let j1: Value = serde_json::from_slice(&collect_body(resp1).await).unwrap();

    let fr1 = j1["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert_eq!(
        fr1, "tool_calls",
        "S3 turn1: finish_reason must be tool_calls, got: {fr1:?}\nresponse: {j1}"
    );
    let tcs = j1["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap_or_else(|| panic!("S3 turn1: tool_calls must be an array\nresponse: {j1}"));
    assert!(!tcs.is_empty(), "S3 turn1: tool_calls must be non-empty");
    let tc_id = tcs[0]["id"].as_str().unwrap_or("tool_0").to_string();
    let tc_name = tcs[0]["function"]["name"].as_str().unwrap_or("");
    assert_eq!(tc_name, "get_weather", "S3 turn1: function name must be get_weather");

    // --- Turn 2: include tool result → must produce text continuation ---
    let app2 = build_router(build_app_state(job_tx));
    let body2 = json!({
        "model": "test-model",
        "max_tokens": 200,
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": "Sunny, 22°C"
            }
        ]
    });
    let resp2 = app2.oneshot(post_json("/v1/chat/completions", &body2)).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let j2: Value = serde_json::from_slice(&collect_body(resp2).await).unwrap();

    let fr2 = j2["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert_eq!(
        fr2, "stop",
        "S3 turn2: finish_reason must be stop (text continuation), got: {fr2:?}\nresponse: {j2}"
    );

    let content2 = j2["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(
        !content2.is_empty(),
        "S3 turn2: content must be non-empty text continuation\nresponse: {j2}"
    );

    // Must NOT be another tool call
    let re_toolcall = j2["choices"][0]["message"]["tool_calls"].as_array();
    assert!(
        re_toolcall.map(|a| a.is_empty()).unwrap_or(true),
        "S3 turn2: must not produce another tool call\nresponse: {j2}"
    );

    eprintln!("✓ S3 (WL-04): multi-turn chain — turn1 tool call → turn2 text continuation");
}

// ===========================================================================
// Section GAP-1: OpenAI stream_options.include_usage
//
// When the client sets stream_options.include_usage=true, the OpenAI
// streaming surface must emit ONE extra usage-only chunk (empty choices[],
// populated usage) AFTER the final_chunk and BEFORE data: [DONE]. When
// include_usage is absent/false, no such chunk is emitted (the current
// final_chunk still carries usage, unchanged).
// ===========================================================================

/// Parse an OpenAI SSE body into the list of JSON chunk objects (skips the
/// terminal `[DONE]` sentinel and any non-JSON / keep-alive lines).
fn parse_openai_chunks(raw: &str) -> Vec<Value> {
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .collect()
}

/// include_usage=true → an extra chunk with `choices:[]` and populated
/// `usage` appears immediately before `data: [DONE]`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_openai_streaming_include_usage_emits_usage_chunk() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model", "max_tokens": 50, "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    assert!(raw.contains("data: [DONE]"), "stream must end with [DONE]");

    let chunks = parse_openai_chunks(&raw);
    // The LAST parsed JSON chunk (just before [DONE]) must be the
    // usage-only chunk: empty choices[], populated usage, no laiath_metrics.
    let last = chunks.last().expect("at least one chunk");
    let choices = last["choices"].as_array().expect("choices must be array");
    assert!(choices.is_empty(), "usage chunk must have empty choices[]: {last}");
    // The trailing chunk carries a populated usage OBJECT (not null).
    assert!(last.get("usage").map(|u| u.is_object()).unwrap_or(false),
        "usage chunk must carry a populated usage object: {last}");
    let total = last.pointer("/usage/total_tokens").and_then(|v| v.as_u64());
    assert!(total.is_some(), "usage.total_tokens must be present: {last}");
    assert!(last.get("laiath_metrics").is_none(),
        "usage-only chunk must NOT carry laiath_metrics: {last}");

    // The chunk before it must be the final_chunk (carries finish_reason).
    let final_chunk = &chunks[chunks.len() - 2];
    assert_eq!(
        final_chunk["choices"][0]["finish_reason"].as_str(),
        Some("stop"),
        "chunk before usage chunk must be the final_chunk: {final_chunk}"
    );
    // GAP-1 (include_usage=true): the real usage rides on exactly ONE chunk —
    // the trailing usage-only chunk above. Per the OpenAI/sglang/vllm wire,
    // the finish chunk carries an EXPLICIT `"usage": null` (key PRESENT, value
    // null — NOT omitted) plus laiath_metrics (benchmark tooling reads metrics
    // off the finish chunk). Distinguish "key present = null" (Some(Null))
    // from "key absent" (None) via `.get("usage")`.
    assert_eq!(final_chunk.get("usage"), Some(&Value::Null),
        "include_usage=true: final_chunk must carry explicit usage:null (present, null): {final_chunk}");
    assert!(final_chunk.get("laiath_metrics").is_some(),
        "include_usage=true: final_chunk must still carry laiath_metrics: {final_chunk}");

    // Every content/role chunk (all chunks except the trailing usage-only one)
    // must ALSO carry explicit `"usage": null` when include_usage=true.
    for c in &chunks[..chunks.len() - 1] {
        assert_eq!(c.get("usage"), Some(&Value::Null),
            "include_usage=true: every content/finish chunk must carry usage:null: {c}");
    }
    eprintln!("✓ include_usage=true: content+finish chunks carry usage:null; trailing chunk carries populated usage before [DONE]");
}

/// include_usage absent → NO usage-only chunk. The final chunk (with
/// finish_reason + usage + laiath_metrics) remains the last JSON chunk.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_openai_streaming_without_include_usage_has_no_extra_chunk() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model", "max_tokens": 50, "stream": true,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(collect_body(resp).await).unwrap();

    let chunks = parse_openai_chunks(&raw);
    // No chunk may have an empty choices[] (that shape only exists for the
    // opt-in usage chunk).
    for c in &chunks {
        let choices = c["choices"].as_array().expect("choices must be array");
        assert!(!choices.is_empty(),
            "no usage-only (empty choices[]) chunk allowed without include_usage: {c}");
    }
    // The last JSON chunk is the final_chunk: finish_reason present, and it
    // still carries a POPULATED usage object + laiath_metrics for benchmark
    // tooling (byte-identical to the pre-GAP-1 wire).
    let last = chunks.last().expect("at least one chunk");
    assert_eq!(last["choices"][0]["finish_reason"].as_str(), Some("stop"));
    assert!(last.get("usage").map(|u| u.is_object()).unwrap_or(false),
        "final_chunk must still carry a populated usage object: {last}");
    assert!(last.get("laiath_metrics").is_some(),
        "final_chunk must still carry laiath_metrics");
    // Every content/role chunk EXCEPT the final one must OMIT the usage key
    // entirely (key ABSENT, not present-null) when include_usage is absent.
    for c in &chunks[..chunks.len() - 1] {
        assert!(c.get("usage").is_none(),
            "include_usage absent: content chunks must OMIT usage key (absent): {c}");
    }
    eprintln!("✓ include_usage absent → content chunks omit usage key; final_chunk carries populated usage; no extra chunk");
}

/// include_usage=false (explicit) behaves the same as absent — no extra chunk.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn test_openai_streaming_include_usage_false_has_no_extra_chunk() {
    let app = build_router(test_state());
    let body = json!({
        "model": "test-model", "max_tokens": 50, "stream": true,
        "stream_options": {"include_usage": false},
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let chunks = parse_openai_chunks(&raw);
    for c in &chunks {
        let choices = c["choices"].as_array().expect("choices must be array");
        assert!(!choices.is_empty(),
            "include_usage=false must not emit a usage-only chunk: {c}");
    }
    eprintln!("✓ include_usage=false → no extra usage chunk");
}

// ===========================================================================
// Section: execution_plan HTTP behaviour (status-only 400, extras routing)
// ===========================================================================

type CapturedExtras = Arc<std::sync::Mutex<Vec<Option<HashMap<String, String>>>>>;

/// Standard mock that records each received job's `engine_request.extras`.
fn capturing_state(
    profiles: HashMap<String, laiath_api::virtual_profiles::VirtualProfile>,
) -> (AppState, CapturedExtras) {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let captured: CapturedExtras = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cap = captured.clone();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            cap.lock().unwrap().push(job.engine_request.extras.clone());
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let _ = job.tok_tx.try_send(TokenEvent::Content("hello".into()));
            let _ = job.done.send(Ok(Outcome {
                prompt_tokens: n,
                completion_tokens: 1,
                reasoning_tokens: 0,
                content_tokens: 1,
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
    let mut st = build_app_state(job_tx);
    st.virtual_profiles = Arc::new(profiles);
    (st, captured)
}

/// spec2 §4.1 example plan (`:179-202`).
fn spec2_plan_41() -> Value {
    json!({
        "schema_version": "1.0",
        "plan_id": "<uuid>",
        "idempotency_key": "<uuid>",
        "tenant": {"id": "t-001", "privacy_domain": "internal"},
        "lineage": {"request_id": "req-abc", "session_id": "sub-agent-42"},
        "workload": {
            "phase": "decode", "task_class": "interactive",
            "fanout_group": "main-agent-01", "topology": "multi_agent",
            "agent_type": "subagent_leader", "evict_policy": "uniform"
        },
        "placement_hints": [
            {"object_class": "kv_prefix", "action": "pin", "priority": 3,
             "ttl_ms": 600000, "share_scope": "GLOBAL"}
        ]
    })
}

/// spec2 §4.4 status-only plan (`:392-398`).
fn spec2_plan_44() -> Value {
    json!({
        "plan_id": "<orig plan_id>",
        "idempotency_key": "<new uuid>",
        "placement_hints": [{"action": "evict", "priority": 0, "ttl_ms": 0}]
    })
}

fn user_msg() -> Value {
    json!([{"role": "user", "content": "Hi"}])
}

async fn assert_status_only_400(app: axum::Router, body: Value) {
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains("status-only update (messages: []) is not supported"), "{v}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn exec_plan_status_only_400_no_dispatch() {
    let (st, cap) = capturing_state(HashMap::new());
    let app = build_router(st);
    assert_status_only_400(app.clone(), json!({
        "model": "test-model", "messages": [], "execution_plan": spec2_plan_44()
    })).await;
    assert_status_only_400(app, json!({
        "model": "test-model", "messages": [], "stream": true, "execution_plan": spec2_plan_44()
    })).await;

    // RT-27: a virtual profile with a system prompt must not make the request dispatchable.
    let prof: laiath_api::virtual_profiles::VirtualProfile =
        serde_json::from_value(json!({"system": "S"})).unwrap();
    let mut profiles = HashMap::new();
    profiles.insert("vp-model".to_string(), prof);
    let (st2, cap2) = capturing_state(profiles);
    assert_status_only_400(build_router(st2), json!({
        "model": "vp-model", "messages": [], "execution_plan": spec2_plan_44()
    })).await;

    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(cap.lock().unwrap().len(), 0, "status-only must not reach the engine");
    assert_eq!(cap2.lock().unwrap().len(), 0, "virtual-profile status-only must not reach the engine");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn exec_plan_status_only_plan_with_messages_dispatches() {
    let (st, cap) = capturing_state(HashMap::new());
    let app = build_router(st);
    let body = json!({"model": "test-model", "messages": user_msg(), "execution_plan": spec2_plan_44()});
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = collect_body(resp).await;
    assert_eq!(cap.lock().unwrap().len(), 1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn exec_plan_spec2_example_no_report_keys() {
    for stream in [false, true] {
        let (st, cap) = capturing_state(HashMap::new());
        let app = build_router(st);
        let body = json!({
            "model": "test-model", "messages": user_msg(), "stream": stream,
            "execution_plan": spec2_plan_41()
        });
        let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "stream={stream}");
        let raw = String::from_utf8(collect_body(resp).await).unwrap();
        let metrics = if stream {
            parse_openai_chunks(&raw).into_iter().rev()
                .find_map(|c| c.get("laiath_metrics").filter(|m| !m.is_null()).cloned())
                .expect("final SSE frame must carry laiath_metrics")
        } else {
            let v: Value = serde_json::from_str(&raw).unwrap();
            v["laiath_metrics"].clone()
        };
        assert!(metrics.is_object(), "laiath_metrics must be an object (stream={stream}): {metrics}");
        assert!(metrics.get("execution_plan").is_none(), "{metrics}");
        assert!(metrics.get("cache_feedback").is_none(), "{metrics}");
        let jobs = cap.lock().unwrap();
        assert_eq!(jobs.len(), 1, "stream={stream}");
        let ex = jobs[0].as_ref().expect("extras present");
        assert_eq!(ex["engine.evict_policy"], "UNIFORM_PREFIX");
        assert_eq!(ex["engine.evict_policy_src"], "evict_policy");
        assert_eq!(ex["engine.agent_type"], "subagent_leader");
        assert_eq!(ex["engine.topology"], "multi_agent");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn exec_plan_hints_any_shape_accepted() {
    for hints in [json!({}), json!("x"), json!([1])] {
        let (st, cap) = capturing_state(HashMap::new());
        let app = build_router(st);
        let body = json!({
            "model": "test-model", "messages": user_msg(),
            "execution_plan": {"workload": {"evict_policy": "LRU"}, "placement_hints": hints}
        });
        let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "hints={hints}");
        let _ = collect_body(resp).await;
        let jobs = cap.lock().unwrap();
        assert_eq!(jobs.len(), 1, "hints={hints}");
        assert_eq!(jobs[0].as_ref().unwrap()["engine.evict_policy"], "RECENT", "hints={hints}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn exec_plan_unknown_agent_type_log_only() {
    let (st, cap) = capturing_state(HashMap::new());
    let app = build_router(st);
    let body = json!({
        "model": "test-model", "messages": user_msg(),
        "execution_plan": {"workload": {"agent_type": "MAIN_AGENT"}}
    });
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value = serde_json::from_slice(&collect_body(resp).await).unwrap();
    assert!(v["laiath_metrics"].is_object(), "{v}");
    assert!(
        v["laiath_metrics"].get("warnings").map_or(true, |w| w.as_array().map_or(true, |a| a.is_empty())),
        "unknown agent_type must not add a warning: {v}"
    );
    let jobs = cap.lock().unwrap();
    assert_eq!(jobs.len(), 1);
    assert!(jobs[0].as_ref().map_or(true, |e| !e.contains_key("engine.agent_type")));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn exec_plan_empty_messages_without_plan_dispatches() {
    let (st, cap) = capturing_state(HashMap::new());
    let app = build_router(st);
    let body = json!({"model": "test-model", "messages": []});
    let resp = app.oneshot(post_json("/v1/chat/completions", &body)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = collect_body(resp).await;
    assert_eq!(cap.lock().unwrap().len(), 1);
}

// ===========================================================================
// Section: OpenAI streaming == non-streaming (ST1) and finish_reason totality (F1)
//
// Design invariants (plan.md ST1/F1): for every outcome shape and every split
// point of the generated strings, assemble(stream) == non-stream for content,
// reasoning_content, tool_calls, finish_reason and usage; every frame validates
// against the chat.completion.chunk shape; the stream ends usage chunk -> [DONE]
// after a non-null finish_reason; finish_reason is a total function of the
// FinishReason enum (a new variant must fail to compile or fail the test).
// Shape reference: the Anthropic assembled == non-stream test earlier in this file.
// Mock rule: each logical tool call is ONE ToolCall delta (the non-stream path
// maps deltas one-to-one, handler.rs:439-450) and no `<tool_call>` text appears in
// Content/Reasoning events (handler.rs:417-422).
// ===========================================================================

/// Plain-data engine event (TokenEvent is not Clone; events are built per job).
#[derive(Clone)]
enum Ev {
    C(String),
    R(String),
    T { index: u32, id: String, name: String, args: String },
}

fn ev_to_token(e: &Ev) -> TokenEvent {
    match e {
        Ev::C(s) => TokenEvent::Content(s.clone()),
        Ev::R(s) => TokenEvent::Reasoning(s.clone()),
        Ev::T { index, id, name, args } => TokenEvent::ToolCall(ToolCallDelta {
            index: *index,
            id: Some(id.clone()),
            r#type: Some("function".to_string()),
            function: Some(FunctionCallDelta {
                name: Some(name.clone()),
                arguments: Some(args.clone()),
            }),
        }),
    }
}

fn outcome(finish: FinishReason, prompt: u32, completion: u32, reasoning: u32, content: u32) -> Outcome {
    Outcome {
        prompt_tokens: prompt,
        completion_tokens: completion,
        reasoning_tokens: reasoning,
        content_tokens: content,
        prefill_ms: 1,
        decode_ms: 2,
        server_ttft_ms: 1,
        sys_decode_active_ms: 0,
        sys_decode_tokens: 0,
        finish_reason: finish,
        actual_prefill_tokens: prompt,
        cache_efficiency: 0.0,
        expert_cache_hit_rate: 0.0,
        histograms: None,
        features: laiath_api::engine::FeatureTrace::default(),
        error_detail: None,
        session_slot: 0,
        matched_stop_sequence: None,
    }
}

/// Mock engine that replays `events` then `finish` for every job (many jobs per state).
fn scripted_state(events: Vec<Ev>, finish: FinishReason) -> AppState {
    scripted_state_arch(events, finish, "qwen35moe")
}

fn scripted_state_arch(events: Vec<Ev>, finish: FinishReason, arch: &str) -> AppState {
    let events = Arc::new(events);
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let n = job.engine_request.messages.len() as u32 * 4;
            let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
            let mut r = 0u32;
            let mut c = 0u32;
            for e in events.iter() {
                match e {
                    Ev::R(_) => r += 1,
                    _ => c += 1,
                }
                let _ = job.tok_tx.try_send(ev_to_token(e));
            }
            let _ = job.done.send(Ok(outcome(finish, n, r + c, r, c)));
        }
    });
    build_app_state_arch(job_tx, arch)
}

fn st1_body(stream: bool, include_usage: bool) -> Value {
    let mut b = json!({
        "model": "test-model", "max_tokens": 200, "stream": stream,
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": weather_tools()
    });
    if stream && include_usage {
        b["stream_options"] = json!({"include_usage": true});
    }
    b
}

async fn fetch_stream_raw(app: &axum::Router, include_usage: bool) -> String {
    let resp = app
        .clone()
        .oneshot(post_json("/v1/chat/completions", &st1_body(true, include_usage)))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    String::from_utf8(collect_body(resp).await).unwrap()
}

async fn fetch_nonstream(app: &axum::Router) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(post_json("/v1/chat/completions", &st1_body(false, false)))
        .await
        .unwrap();
    let st = resp.status();
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap_or(Value::Null);
    (st, j)
}

/// Validate one chat.completion.chunk frame against the OpenAI chunk shape.
fn check_chunk_shape(v: &Value) {
    assert_eq!(v["object"], "chat.completion.chunk", "frame object: {v}");
    assert!(v["id"].is_string(), "frame id must be a string: {v}");
    assert!(v["created"].is_number(), "frame created must be a number: {v}");
    assert!(v["model"].is_string(), "frame model must be a string: {v}");
    let choices = v["choices"].as_array().unwrap_or_else(|| panic!("choices must be an array: {v}"));
    if choices.is_empty() {
        assert!(v["usage"].is_object(), "a choices:[] frame must be the usage frame: {v}");
    }
    assert!(
        v.get("usage").map(|u| u.is_null() || u.is_object()).unwrap_or(true),
        "usage must be absent, null or an object: {v}"
    );
    for c in choices {
        assert!(c["index"].is_number(), "choice index: {v}");
        let delta = c["delta"].as_object().unwrap_or_else(|| panic!("delta must be an object: {v}"));
        for k in delta.keys() {
            assert!(
                matches!(k.as_str(), "role" | "content" | "reasoning_content" | "tool_calls"),
                "unexpected delta key {k:?}: {v}"
            );
        }
        for k in ["content", "reasoning_content", "role"] {
            if let Some(x) = delta.get(k) {
                assert!(x.is_string() || x.is_null(), "delta.{k} must be a string: {v}");
            }
        }
        if let Some(tcs) = delta.get("tool_calls") {
            let tcs = tcs.as_array().unwrap_or_else(|| panic!("delta.tool_calls must be an array: {v}"));
            for tc in tcs {
                assert!(tc["index"].is_number(), "tool_call index: {v}");
            }
        }
        let fr = &c["finish_reason"];
        assert!(fr.is_null() || fr.is_string(), "finish_reason must be null or a string: {v}");
    }
}

/// Parse every `data:` line of an OpenAI SSE body; non-`[DONE]` payloads must be
/// valid JSON frames (parse_openai_chunks silently drops bad ones, so count them).
fn validated_frames(raw: &str) -> Vec<Value> {
    let data_lines = raw
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .count();
    let frames = parse_openai_chunks(raw);
    assert_eq!(frames.len(), data_lines, "every data frame must be valid JSON:\n{raw}");
    for f in &frames {
        check_chunk_shape(f);
    }
    frames
}

#[derive(Debug, PartialEq)]
struct Assembled {
    content: String,
    reasoning: String,
    /// (id, type, name, arguments) in index order
    tools: Vec<(String, String, String, String)>,
    /// every non-null finish_reason seen, joined by '|' (exactly one is expected)
    finish: String,
    /// (prompt, completion, total)
    usage: Option<(u64, u64, u64)>,
}

fn usage_triple(u: &Value) -> Option<(u64, u64, u64)> {
    Some((
        u.get("prompt_tokens")?.as_u64()?,
        u.get("completion_tokens")?.as_u64()?,
        u.get("total_tokens")?.as_u64()?,
    ))
}

fn assemble_stream(frames: &[Value]) -> Assembled {
    let mut a = Assembled {
        content: String::new(),
        reasoning: String::new(),
        tools: vec![],
        finish: String::new(),
        usage: None,
    };
    let mut by_idx: std::collections::BTreeMap<u64, (String, String, String, String)> = Default::default();
    let mut finishes: Vec<String> = vec![];
    for f in frames {
        let choices = f["choices"].as_array().cloned().unwrap_or_default();
        if choices.is_empty() {
            if let Some(u) = f.get("usage").and_then(usage_triple) {
                a.usage = Some(u);
            }
        }
        for c in &choices {
            let d = &c["delta"];
            if let Some(s) = d["content"].as_str() {
                a.content.push_str(s);
            }
            if let Some(s) = d["reasoning_content"].as_str() {
                a.reasoning.push_str(s);
            }
            if let Some(tcs) = d["tool_calls"].as_array() {
                for tc in tcs {
                    let e = by_idx.entry(tc["index"].as_u64().unwrap()).or_default();
                    if let Some(s) = tc["id"].as_str() {
                        e.0 = s.to_string();
                    }
                    if let Some(s) = tc["type"].as_str() {
                        e.1 = s.to_string();
                    }
                    if let Some(s) = tc["function"]["name"].as_str() {
                        e.2 = s.to_string();
                    }
                    if let Some(s) = tc["function"]["arguments"].as_str() {
                        e.3.push_str(s);
                    }
                }
            }
            if let Some(s) = c["finish_reason"].as_str() {
                finishes.push(s.to_string());
            }
        }
    }
    a.tools = by_idx.into_values().collect();
    a.finish = finishes.join("|");
    a
}

fn assemble_nonstream(j: &Value) -> Assembled {
    let m = &j["choices"][0]["message"];
    let tools = m["tool_calls"]
        .as_array()
        .map(|v| {
            v.iter()
                .map(|tc| {
                    (
                        tc["id"].as_str().unwrap_or("").to_string(),
                        tc["type"].as_str().unwrap_or("").to_string(),
                        tc["function"]["name"].as_str().unwrap_or("").to_string(),
                        tc["function"]["arguments"].as_str().unwrap_or("").to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    Assembled {
        content: m["content"].as_str().unwrap_or("").to_string(),
        reasoning: m["reasoning_content"].as_str().unwrap_or("").to_string(),
        tools,
        finish: j["choices"][0]["finish_reason"].as_str().unwrap_or("").to_string(),
        usage: j.get("usage").and_then(usage_triple),
    }
}

/// Every interior char boundary of `s` (A9; exhaustive for strings <= 256 B).
fn split_points(s: &str) -> Vec<(String, String)> {
    assert!(s.len() <= 256, "A9: exhaustive splitting is defined for strings <= 256 B");
    s.char_indices()
        .map(|(i, _)| i)
        .filter(|&i| i > 0)
        .map(|i| (s[..i].to_string(), s[i..].to_string()))
        .collect()
}

const ST1_TEXT: &str = "Héllo, wörld! 你好";
const ST1_REASON: &str = "think hard, 考える";

fn tool_ev() -> Ev {
    Ev::T {
        index: 0,
        id: "tc_st1_0001".into(),
        name: "get_weather".into(),
        args: "{\"city\":\"Paris\"}".into(),
    }
}

/// (label, events, finish) for every outcome shape x split point.
fn st1_cases() -> Vec<(String, Vec<Ev>, FinishReason)> {
    let mut out = vec![];
    // shape 1: text, split at every boundary
    for (k, (a, b)) in split_points(ST1_TEXT).into_iter().enumerate() {
        out.push((format!("text@{k}"), vec![Ev::C(a), Ev::C(b)], FinishReason::Stop));
    }
    // shape 2: reasoning + text; split reasoning (text fixed in 2), then split text
    let (t0, t1) = split_points(ST1_TEXT).remove(3);
    for (k, (a, b)) in split_points(ST1_REASON).into_iter().enumerate() {
        out.push((
            format!("reasoning+text:r@{k}"),
            vec![Ev::R(a), Ev::R(b), Ev::C(t0.clone()), Ev::C(t1.clone())],
            FinishReason::Stop,
        ));
    }
    let (r0, r1) = split_points(ST1_REASON).remove(2);
    for (k, (a, b)) in split_points(ST1_TEXT).into_iter().enumerate() {
        out.push((
            format!("reasoning+text:c@{k}"),
            vec![Ev::R(r0.clone()), Ev::R(r1.clone()), Ev::C(a), Ev::C(b)],
            FinishReason::Stop,
        ));
    }
    // shape 3: tool call opened inside reasoning (reasoning events, then ONE ToolCall delta)
    for (k, (a, b)) in split_points(ST1_REASON).into_iter().enumerate() {
        out.push((
            format!("tool-in-reasoning@{k}"),
            vec![Ev::R(a), Ev::R(b), tool_ev()],
            FinishReason::ToolCalls,
        ));
    }
    out
}

/// RT-26: gemma4 capability gate admits tools + SSE assembly of a scripted
/// tool-call delta at every content split. No gemma4 parser/Router runs in the mock
/// (not l1-streaming gemma4 evidence; see WP4 U1 / WP5 U1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_stream_gemma4_tool_call_all_splits() {
    let mut n = 0;
    for (k, (a, b)) in split_points(ST1_TEXT).into_iter().enumerate() {
        let events = vec![Ev::C(a), Ev::C(b), tool_ev()];
        let app = build_router(scripted_state_arch(events, FinishReason::ToolCalls, "gemma4"));
        let (st, j) = fetch_nonstream(&app).await;
        assert_eq!(st, StatusCode::OK, "[gemma4@{k}] non-stream status (gate must admit tools): {j}");
        let expected = assemble_nonstream(&j);
        assert!(expected.finish.contains("tool_calls"), "[gemma4@{k}] finish: {}", expected.finish);
        let raw = fetch_stream_raw(&app, true).await;
        let got = assemble_stream(&validated_frames(&raw));
        assert_eq!(got, expected, "[gemma4@{k}] assembled stream != non-stream\n{raw}");
        n += 1;
    }
    assert!(n > 0);
    eprintln!("ST1 gemma4 splits checked={n}");
}

fn g4_think_events() -> Vec<Ev> {
    // The mock engine bypasses the engine-side Router (engine.rs `Router::with_thinking`, covered by
    // engine::tests::router_gemma4_think_split_every_split), so script its output: Reasoning then Content.
    vec![Ev::R("rea".to_string()), Ev::R("son".to_string()), Ev::C("ans".to_string()), Ev::C("wer".to_string())]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_gemma4_thinking_nonstream_and_stream_equal() {
    // gemma4 has no default thinking: the request opts in (the Router splits only then).
    let think_body = |stream: bool| {
        let mut b = st1_body(stream, stream);
        b["chat_template_kwargs"] = json!({"enable_thinking": true});
        b
    };
    let app = build_router(scripted_state_arch(g4_think_events(), FinishReason::Stop, "gemma4"));
    let resp = app.clone().oneshot(post_json("/v1/chat/completions", &think_body(false))).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j: Value = serde_json::from_slice(&collect_body(resp).await).unwrap_or(Value::Null);
    let m = &j["choices"][0]["message"];
    assert_eq!(m["reasoning_content"].as_str(), Some("reason"), "{j}");
    assert_eq!(m["content"].as_str(), Some("answer"), "{j}");
    let expected = assemble_nonstream(&j);
    let resp = app.clone().oneshot(post_json("/v1/chat/completions", &think_body(true))).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(collect_body(resp).await).unwrap();
    let got = assemble_stream(&validated_frames(&raw));
    assert_eq!(got.reasoning, "reason", "{raw}");
    assert_eq!(got.content, "answer", "{raw}");
    assert_eq!(got, expected, "assembled stream != non-stream\n{raw}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn anthropic_gemma4_thinking_block_before_text() {
    let app = build_router(scripted_state_arch(g4_think_events(), FinishReason::Stop, "gemma4"));
    let mut body = default_stream_body();
    body["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
    let (_, _raw, events) = stream_anthropic(app, &body).await;
    assert!(!events.iter().any(|(t, _)| t == "error"), "error event: {events:?}");
    let starts: Vec<(u64, String)> = events
        .iter()
        .filter(|(t, _)| t == "content_block_start")
        .map(|(_, d)| {
            (
                d["index"].as_u64().unwrap(),
                d.pointer("/content_block/type").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            )
        })
        .collect();
    let think = starts.iter().find(|(_, t)| t == "thinking").expect("thinking block").0;
    let text = starts.iter().find(|(_, t)| t == "text").expect("text block").0;
    assert!(think < text, "thinking index {think} must precede text index {text}: {starts:?}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_stream_assembled_equals_nonstream_all_splits() {
    let cases = st1_cases();
    let n = cases.len();
    for (label, events, finish) in cases {
        let app = build_router(scripted_state(events, finish));
        let (st, j) = fetch_nonstream(&app).await;
        assert_eq!(st, StatusCode::OK, "[{label}] non-stream status: {j}");
        let expected = assemble_nonstream(&j);
        let raw = fetch_stream_raw(&app, true).await;
        let got = assemble_stream(&validated_frames(&raw));
        assert_eq!(got, expected, "[{label}] assembled stream != non-stream\n{raw}");
        assert!(got.usage.is_some(), "[{label}] include_usage must yield a usage frame");
        assert_eq!(got.finish.matches('|').count(), 0, "[{label}] exactly one finish_reason: {}", got.finish);
    }
    eprintln!("ST1 splits checked={n}");

    // Frame mutants: a corrupted frame list must NOT assemble to the non-stream result.
    let events = vec![
        Ev::R("think ".into()),
        Ev::R("hard".into()),
        Ev::C("Hé".into()),
        Ev::C("llo".into()),
    ];
    let app = build_router(scripted_state(events, FinishReason::Stop));
    let (_, j) = fetch_nonstream(&app).await;
    let expected = assemble_nonstream(&j);
    let frames = validated_frames(&fetch_stream_raw(&app, true).await);
    assert_eq!(assemble_stream(&frames), expected, "mutant baseline must assemble clean");
    let content_frames: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f["choices"][0]["delta"]["content"].as_str().map(|s| !s.is_empty()).unwrap_or(false))
        .map(|(i, _)| i)
        .collect();
    assert!(content_frames.len() >= 2, "mutants need >= 2 content frames: {frames:?}");
    let (i0, i1) = (content_frames[0], content_frames[1]);

    let mut drop = frames.clone();
    drop.remove(i0);
    let mut dup = frames.clone();
    dup.insert(i0, frames[i0].clone());
    let mut reorder = frames.clone();
    reorder.swap(i0, i1);

    let mut caught = 0;
    let mut enumerated = 0;
    for (name, m) in [("mutate_frame_drop", drop), ("mutate_frame_dup", dup), ("mutate_frame_reorder", reorder)] {
        enumerated += 1;
        if assemble_stream(&m) != expected {
            caught += 1;
            println!("MUTANT-CAUGHT {name}");
        } else {
            println!("MUTANT-SURVIVED {name}");
        }
    }
    println!("MUTANTS enumerated={enumerated} caught={caught}");
    assert_eq!(caught, enumerated, "a frame mutant survived: assembly is not sensitive to frame drop/dup/reorder");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_stream_terminates_done() {
    let events = vec![Ev::R(ST1_REASON.into()), Ev::C(ST1_TEXT.into())];
    let app = build_router(scripted_state(events, FinishReason::Stop));

    // include_usage = true: finish chunk -> usage chunk (choices:[]) -> [DONE]
    let raw = fetch_stream_raw(&app, true).await;
    let data: Vec<&str> = raw.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.last().copied(), Some("[DONE]"), "last data frame must be [DONE]:\n{raw}");
    assert_eq!(data.iter().filter(|d| **d == "[DONE]").count(), 1, "exactly one [DONE]");
    let frames = validated_frames(&raw);
    let last = frames.last().unwrap();
    assert!(last["choices"].as_array().unwrap().is_empty(), "usage chunk precedes [DONE]: {last}");
    assert!(last["usage"].is_object(), "usage chunk carries usage: {last}");
    let prev = &frames[frames.len() - 2];
    assert!(prev["choices"][0]["finish_reason"].is_string(), "usage chunk follows a non-null finish_reason: {prev}");
    // finish_reason appears exactly once and before the usage chunk
    let n_fin = frames.iter().filter(|f| f["choices"][0]["finish_reason"].is_string()).count();
    assert_eq!(n_fin, 1, "exactly one non-null finish_reason");

    // include_usage = false: [DONE] directly after the finish chunk
    let raw = fetch_stream_raw(&app, false).await;
    let data: Vec<&str> = raw.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.last().copied(), Some("[DONE]"), "last data frame must be [DONE]:\n{raw}");
    let frames = validated_frames(&raw);
    assert!(
        frames.last().unwrap()["choices"][0]["finish_reason"].is_string(),
        "[DONE] must follow a chunk with non-null finish_reason"
    );
}

const FINISH_ALL: [FinishReason; 8] = [
    FinishReason::Stop,
    FinishReason::Length,
    FinishReason::Cancelled,
    FinishReason::ToolCalls,
    FinishReason::ContentFilter,
    FinishReason::CapacityExhausted,
    FinishReason::Error,
    FinishReason::InvalidRequest,
];

/// Exhaustive, no `_` arm: a new FinishReason variant fails to compile here.
fn finish_wire(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::CapacityExhausted => "capacity_exhausted",
        FinishReason::Error => "error",
        FinishReason::InvalidRequest => "invalid_request",
    }
}

fn is_error_outcome(r: FinishReason) -> bool {
    match r {
        FinishReason::Cancelled | FinishReason::CapacityExhausted | FinishReason::Error | FinishReason::InvalidRequest => true,
        FinishReason::Stop | FinishReason::Length | FinishReason::ToolCalls | FinishReason::ContentFilter => false,
    }
}

/// Variant idents of `pub enum <name> {` in `src` (doc comments and attributes skipped).
fn enum_variants(src: &str, header: &str) -> Vec<String> {
    let start = src.find(header).unwrap_or_else(|| panic!("{header} not found in source"));
    let body = &src[start + header.len()..];
    let end = body.find("\n}").expect("enum end");
    body[..end]
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("//") && !l.starts_with('#'))
        .map(|l| l.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect::<String>())
        .filter(|v| v.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn openai_finish_reason_total() {
    // Layer 1: FinishReason variants listed from source must equal the array above.
    let schema_src = include_str!("../src/protocol/openai/schema.rs");
    let l1 = enum_variants(schema_src, "pub enum FinishReason {");
    assert_eq!(l1.len(), FINISH_ALL.len(), "FinishReason variants in source {l1:?} != FINISH_ALL: add the new variant to FINISH_ALL and finish_wire");
    for (v, r) in l1.iter().zip(FINISH_ALL.iter()) {
        assert_eq!(*v, format!("{r:?}"), "variant order/name mismatch with FINISH_ALL");
    }
    println!("OUTCOMES n={}", l1.len());

    // Every variant maps to its wire string through the real handler (stream and non-stream).
    for r in FINISH_ALL {
        let wire = finish_wire(r);
        assert_eq!(serde_json::to_value(r).unwrap(), json!(wire), "serde wire string for {r:?}");
        let app = build_router(scripted_state(vec![Ev::C("x".into())], r));
        let raw = fetch_stream_raw(&app, false).await;
        let frames = validated_frames(&raw);
        let fin: Vec<&str> = frames.iter().filter_map(|f| f["choices"][0]["finish_reason"].as_str()).collect();
        assert_eq!(fin, vec![wire], "stream finish_reason for {r:?}");
        let (st, j) = fetch_nonstream(&app).await;
        match r {
            FinishReason::CapacityExhausted => {
                assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "non-stream CapacityExhausted must be 503: {j}");
            }
            _ => {
                assert_eq!(st, StatusCode::OK, "non-stream {r:?}: {j}");
                assert_eq!(j["choices"][0]["finish_reason"], wire, "non-stream finish_reason for {r:?}");
            }
        }
        if is_error_outcome(r) {
            assert_ne!(wire, "stop", "error outcome {r:?} must never map to stop");
            assert!(!fin.contains(&"stop"), "error outcome {r:?} streamed as stop");
        }
        println!("OUTCOME {r:?} -> {wire}");
    }

    // Layer 2: the engine-ABI enum (#[non_exhaustive], cannot be matched exhaustively
    // from here) is scanned from source; each variant needs an explicit arm to the
    // same-named FinishReason in engine.rs.
    let abi_src = include_str!("../../laiath-engine-abi/src/lib.rs");
    let abi = enum_variants(abi_src, "pub enum RFinishReasonVariant {");
    println!("ABI-OUTCOMES n={}", abi.len());
    assert_eq!(abi.len(), l1.len(), "ABI variants {abi:?} vs api variants {l1:?}");
    let eng = include_str!("../src/engine.rs");
    for v in &abi {
        let arm = format!("Ok(RFinishReasonVariant::{v}) => FinishReason::{v}");
        assert!(eng.contains(&arm), "engine.rs lacks an explicit mapping arm: {arm}");
    }
    // Recorded, not asserted (plan Q13): the wildcard that maps unknown outcomes to stop.
    let anchor = eng.find("rout.finish_reason.as_enum()").expect("finish_reason match anchor");
    match eng[anchor..].find("_ => FinishReason::Stop") {
        Some(off) => {
            let line = eng[..anchor + off].matches('\n').count() + 1;
            println!("KNOWN-ITEM wildcard_stop=laiath-api/src/engine.rs:{line}");
        }
        None => println!("KNOWN-ITEM wildcard_stop=resolved"),
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
