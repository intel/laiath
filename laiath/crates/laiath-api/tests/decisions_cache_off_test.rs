// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! The switch `LAIATH_DECISIONS_CACHE=off`: a request that asks for the cache is answered by the model every time and its
//! receipt says `cache_disabled`; the model card says the capability is off. The switch is read once per process, so this
//! file holds the only test that sets it. Run with `--features "sycl,http"`.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use laiath_api::decisions::config::test_support::ready_gate;
use laiath_api::engine::{Job, TokenEvent};
use laiath_api::engine_metrics::EngineMetrics;
use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

fn state(job_tx: mpsc::Sender<Job>) -> AppState {
    let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
    let _ = engine_arc.set(EngineHandles {
        job_tx,
        model_card: Arc::new(ModelCard { id: "test-model".to_string(), object: "model", created: 0, owned_by: "laiath" }),
        arch: "qwen35".to_string(),
        engine_metrics: Arc::new(EngineMetrics::new()),
    });
    AppState {
        engine: engine_arc,
        ready: Arc::new(AtomicBool::new(true)),
        default_max_tokens: 256,
        default_system: Arc::new("You are a helpful assistant.".to_string()),
        model_aliases: Arc::new(HashMap::new()),
        virtual_profiles: Arc::new(HashMap::new()),
        metrics: Arc::new(laiath_api::metrics::ServerMetrics::new(None)),
        engine_root: None,
        shutdown: Arc::new(tokio::sync::Notify::new()),
        max_ctx: 4096,
        request_log: None,
        response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
        decisions: Arc::new(ready_gate()),
        model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
    }
}

async fn get(st: &AppState, uri: &str) -> Value {
    let resp = build_router(st.clone()).oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap()).await.unwrap();
    serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap()
}

#[laiath_test_macros::laiath_test(
    wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
    model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
    judgment = "deterministic-assert"
)]
#[tokio::test]
async fn with_the_switch_off_the_model_answers_every_time_and_the_receipt_says_why() {
    // SAFETY: this is the only test in this binary and nothing has read the limits yet.
    unsafe { std::env::set_var("LAIATH_DECISIONS_CACHE", "off") };
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let count = Arc::new(Mutex::new(0usize));
    let seen = count.clone();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            *seen.lock().unwrap() += 1;
            let ids: Vec<u32> = job.engine_request.extras.as_ref().unwrap()["engine.allowed_token_ids"]
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect();
            let top: Vec<(String, u32, f32)> = ids.iter().zip([0.0f32, -10.0]).map(|(i, lp)| (format!("t{i}"), *i, lp)).collect();
            let _ = job.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
            let _ = job.done.send(Ok(laiath_api::engine::Outcome {
                prompt_tokens: 40, completion_tokens: 1, reasoning_tokens: 0, content_tokens: 1, prefill_ms: 1, decode_ms: 1,
                server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: FinishReason::Length,
                actual_prefill_tokens: 40, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
                features: laiath_api::engine::FeatureTrace::default(), error_detail: None, session_slot: 0, matched_stop_sequence: None,
            }));
        }
    });
    let st = state(job_tx);
    let b = json!({"model": "test-model", "input": "Evidence.",
        "questions": [{"type": "predicate", "name": "p", "instructions": "Is it?"}],
        "cache": {"scope": "tenant", "ttl_s": 60, "versions": {"policy": "7", "schema": "1", "external_state": "2"}}});
    for _ in 0..2 {
        let resp = build_router(st.clone())
            .oneshot(
                Request::builder().method("POST").uri("/v1/decisions").header("content-type", "application/json")
                    .header("x-laiath-tenant", "t").body(Body::from(b.to_string())).unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
        let m = &v["x_meta"]["cache"];
        assert_eq!((m["status"].as_str(), m["result_source"].as_str()), (Some("bypass"), Some("model")), "{v}");
        assert_eq!(m["requested"]["scope"], "tenant");
        assert_eq!(m["applied"], json!({"scope": "none"}));
        assert_eq!(m["degradation_reason"], "cache_disabled");
        assert_eq!(m["key_version"], json!(laiath_api::decisions::cache::KEY_SCHEMA_VERSION), "{v}");
    }
    assert_eq!(*count.lock().unwrap(), 2, "the model ran for both requests");
    let resp = build_router(st.clone()).oneshot(Request::builder().uri("/v1/metrics").body(Body::empty()).unwrap()).await.unwrap();
    let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
    assert!(text.lines().any(|l| l == "laiath_decisions_cache_degraded_total{reason=\"cache_disabled\"} 2"), "{text}");
    let models = get(&st, "/v1/models").await;
    let card = models["data"].as_array().unwrap().iter().find(|m| m["id"] == "test-model");
    if let Some(card) = card {
        assert_eq!(card["capabilities"]["decision_cache"], false);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
