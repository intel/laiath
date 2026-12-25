// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! `POST /v1/decisions` with the batching switch at its DEFAULT (`LAIATH_DECISIONS_BATCHED` is never set in this
//! binary): an Instant request with N > 1 questions is ONE `Job::Group` (CT-1, CT-6, CT-9). Run with
//! `--features "sycl,http"`.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use laiath_api::decisions::config::test_support::ready_gate;
use laiath_api::decisions::config::DecisionsGate;
use laiath_api::engine::{ChatJob, Job, Outcome, TokenEvent};
use laiath_api::engine_metrics::EngineMetrics;
use laiath_api::error::ApiError;
use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

fn build_state(job_tx: mpsc::Sender<Job>, gate: DecisionsGate) -> AppState {
    let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
    let _ = engine_arc.set(EngineHandles {
        job_tx,
        model_card: Arc::new(ModelCard {
            id: "test-model".to_string(),
            object: "model",
            created: 0,
            owned_by: "laiath",
        }),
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
        decisions: Arc::new(gate),
        model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
    }
}

fn outcome(prompt_tokens: u32, actual_prefill_tokens: u32) -> Outcome {
    Outcome {
        prompt_tokens,
        completion_tokens: 1,
        reasoning_tokens: 0,
        content_tokens: 1,
        prefill_ms: 1,
        decode_ms: 1,
        server_ttft_ms: 1,
        sys_decode_active_ms: 0,
        sys_decode_tokens: 0,
        finish_reason: FinishReason::Length,
        actual_prefill_tokens,
        cache_efficiency: 0.0,
        expert_cache_hit_rate: 0.0,
        histograms: None,
        features: laiath_api::engine::FeatureTrace::default(),
        error_detail: None,
        session_slot: 0,
        matched_stop_sequence: None,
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

async fn call(app: &axum::Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn choice3(name: &str) -> Value {
    json!({"type": "choice", "name": name, "instructions": "Pick.",
           "choices": [{"value": "x"}, {"value": "y"}, {"value": "z"}]})
}

fn body(n: usize) -> Value {
    let qs: Vec<Value> = (0..n).map(|i| choice3(&format!("q{i}"))).collect();
    json!({"model": "test-model", "input": "evidence", "questions": qs})
}

/// Sends a letter read-out preferring letter `fav` and finishes the job with `out`.
fn answer(job: ChatJob, fav: usize, out: Result<Outcome, ApiError>) {
    let ids: Vec<u32> = job.engine_request.extras.as_ref().unwrap()["engine.allowed_token_ids"]
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let lps: Vec<f32> = (0..ids.len()).map(|i| if i == fav { 0.0 } else { -8.0 }).collect();
    let top: Vec<(String, u32, f32)> = ids.iter().zip(&lps).map(|(i, lp)| (format!("t{i}"), *i, *lp)).collect();
    let _ = job.tok_tx.try_send(TokenEvent::ContentLogprob {
        text: "A".into(),
        token_id: ids[fav],
        logprob: 0.0,
        top,
        bytes: vec![],
    });
    let _ = job.done.send(out);
}

/// Records every job kind that reaches the engine. A group member `i` prefers letter `i % 3` and reports prompt
/// size `10 * (i + 1)`; the member named in `fail` gets an error.
#[derive(Default)]
struct Seen {
    chats: usize,
    groups: usize,
    sizes: Vec<usize>,
}

fn group_state(seen: Arc<Mutex<Seen>>, fail: Option<usize>) -> AppState {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        while let Ok(job) = job_rx.recv() {
            match job {
                Job::Chat(c) => {
                    seen.lock().unwrap().chats += 1;
                    let mut o = outcome(7, 7);
                    o.features.prefill_forwards = 1;
                    answer(c, 0, Ok(o));
                }
                Job::Group(members) => {
                    {
                        let mut s = seen.lock().unwrap();
                        s.groups += 1;
                        s.sizes.push(members.len());
                    }
                    for (i, m) in members.into_iter().enumerate() {
                        if fail == Some(i) {
                            let _ = m.done.send(Err(ApiError::internal("member failed".to_string())));
                            continue;
                        }
                        let mut o = outcome(10 * (i as u32 + 1), 10 * (i as u32 + 1));
                        o.features.prefill_forwards = 1;
                        o.features.prefill_group_fwd_id = 9;
                        answer(m, i % 3, Ok(o));
                    }
                }
            }
        }
    });
    build_state(job_tx, ready_gate())
}

macro_rules! dtest {
    ($name:ident, $body:block) => {
        #[laiath_test_macros::laiath_test(
            wl = "ALL",
            suite = "Pre-Checkin,CI",
            tier = "T1",
            status = "active",
            needs_gpu = "no",
            model = "model-agnostic",
            feature = "none",
            exe = "laiath-api",
            api = "OpenAI:/v1/chat/completions",
            judgment = "deterministic-assert"
        )]
        #[tokio::test]
        async fn $name() $body
    };
}

dtest!(decisions_default_group_one_job, {
    let seen: Arc<Mutex<Seen>> = Default::default();
    let app = build_router(group_state(seen.clone(), None));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(3))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    {
        let s = seen.lock().unwrap();
        assert_eq!((s.chats, s.groups, s.sizes.clone()), (0, 1, vec![3]), "one Job::Group, no Job::Chat");
    }
    // answers in question order: member i preferred letter i
    let choices: Vec<(&str, &str)> =
        v["answers"].as_array().unwrap().iter().map(|a| (a["name"].as_str().unwrap(), a["choice"].as_str().unwrap())).collect();
    assert_eq!(choices, vec![("q0", "x"), ("q1", "y"), ("q2", "z")], "{v}");
    // receipt: one job, one forward, state_tokens = 10 + 20 + 30
    assert_eq!(
        v["x_meta"]["coalesce"],
        json!({"questions": 3, "engine_jobs": 1, "prefill_forwards": 1, "state_tokens": 60, "cached_tokens": 0,
               "mode": "batched_forward"}),
        "{v}"
    );
});

dtest!(decisions_default_single_question_is_chat, {
    let seen: Arc<Mutex<Seen>> = Default::default();
    let app = build_router(group_state(seen.clone(), None));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(1))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    {
        let s = seen.lock().unwrap();
        assert_eq!((s.chats, s.groups), (1, 0), "a one-question request takes the serial path");
    }
    assert_eq!(
        v["x_meta"]["coalesce"],
        json!({"questions": 1, "engine_jobs": 1, "prefill_forwards": 1, "state_tokens": 7, "cached_tokens": 0,
               "mode": "none"}),
        "{v}"
    );
});

dtest!(decisions_default_group_member_error_is_atomic, {
    let seen: Arc<Mutex<Seen>> = Default::default();
    let app = build_router(group_state(seen.clone(), Some(1)));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(3))).await;
    assert_eq!(s, StatusCode::BAD_GATEWAY, "{v}");
    assert_eq!(v["error"]["param"], "questions[0]", "{v}");
    assert!(v.get("answers").is_none() && v.get("x_meta").is_none(), "no partial answers or receipt: {v}");
    let s = seen.lock().unwrap();
    assert_eq!((s.chats, s.groups), (0, 1));
});

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
