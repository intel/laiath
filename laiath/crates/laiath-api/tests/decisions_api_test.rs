// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! `POST /v1/decisions` over HTTP against a mock engine on the std `mpsc::Receiver<Job>`
//! (V04, plan DA-1..DA-4, DA-7). Run with `--features "sycl,http"`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use laiath_api::decisions::config::test_support::{ready_gate, LETTER_IDS};
use laiath_api::decisions::config::DecisionsGate;
use laiath_api::engine::{ChatJob, Job, Outcome, TokenEvent};
use laiath_api::engine_metrics::EngineMetrics;
use laiath_api::error::ApiError;
use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

fn build_state(job_tx: mpsc::Sender<Job>, gate: DecisionsGate) -> AppState {
    // These mocks answer `Job::Chat` one question at a time: pin the serial path (the batched path is `Job::Group`).
    static SERIAL: std::sync::Once = std::sync::Once::new();
    // SAFETY: runs once before the switch is first read; set to the same value by every caller of this helper.
    SERIAL.call_once(|| unsafe { std::env::set_var("LAIATH_DECISIONS_BATCHED", "off") });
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

/// Emits a `ContentLogprob` whose `top` lists the allowed letter ids with the given logprobs.
fn send_letters(job: &ChatJob, lps: &[f32]) {
    let ids: Vec<u32> = job.engine_request.extras.as_ref().unwrap()["engine.allowed_token_ids"]
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let top: Vec<(String, u32, f32)> =
        ids.iter().zip(lps).map(|(i, lp)| (format!("t{i}"), *i, *lp)).collect();
    let _ = job.tok_tx.try_send(TokenEvent::ContentLogprob {
        text: "A".into(),
        token_id: ids[0],
        logprob: lps[0],
        top,
        bytes: vec![],
    });
}

type Handler = Box<dyn FnMut(usize, &mpsc::Receiver<Job>, ChatJob) + Send>;

/// Mock engine: `handler(k, job_rx, job)` answers the k-th job (0-based).
fn mock_state(gate: DecisionsGate, mut handler: Handler) -> AppState {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        let mut k = 0;
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            handler(k, &job_rx, job);
            k += 1;
        }
    });
    build_state(job_tx, gate)
}

fn ok_handler() -> Handler {
    Box::new(|_, _, job| {
        let n = job.engine_request.extras.as_ref().unwrap()["engine.allowed_token_ids"]
            .split(',')
            .count();
        let lps: Vec<f32> = (0..n).map(|i| -(i as f32)).collect();
        send_letters(&job, &lps);
        let _ = job.done.send(Ok(outcome(10, 10)));
    })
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

fn predicate() -> Value {
    json!({"type": "predicate", "name": "p", "instructions": "Is it?"})
}

fn choice3() -> Value {
    json!({"type": "choice", "name": "c", "instructions": "Pick.",
           "choices": [{"value": "x"}, {"value": "y"}, {"value": "z"}]})
}

fn score3() -> Value {
    json!({"type": "score", "name": "s", "instructions": "Rate.",
           "levels": [{"label": "low"}, {"label": "mid"}, {"label": "high"}]})
}

fn body(questions: Vec<Value>) -> Value {
    json!({"model": "test-model", "input": "evidence", "questions": questions})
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

dtest!(decisions_validation_over_http, {
    let app = build_router(mock_state(ready_gate(), ok_handler()));
    let many: Vec<Value> = (0..27).map(|i| json!({"value": format!("v{i}")})).collect();
    let cases: Vec<(Request<Body>, u16, &str, Option<&str>, &str)> = vec![
        (
            Request::builder()
                .method("POST")
                .uri("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from("{not json"))
                .unwrap(),
            400,
            "invalid_request_error",
            None,
            "invalid_request_error",
        ),
        (
            post_json("/v1/decisions", &json!({"input": "x", "questions": [predicate()]})),
            400,
            "invalid_request_error",
            Some("model"),
            "invalid_request_error",
        ),
        (
            post_json(
                "/v1/decisions",
                &body(vec![json!({"type": "choice", "instructions": "i", "choices": many})]),
            ),
            400,
            "invalid_request_error",
            Some("questions[0].choices"),
            "too_many_choices",
        ),
        (
            post_json(
                "/v1/decisions",
                &json!({"model": "test-model", "questions": [predicate()],
                        "input": [{"role": "user", "content": [{"type": "input_image"}]}]}),
            ),
            409,
            "capability_unsupported",
            Some("input[0].content[0]"),
            "capability_unsupported",
        ),
    ];
    for (req, status, kind, param, code) in cases {
        let (s, v) = call(&app, req).await;
        assert_eq!(s.as_u16(), status, "{v}");
        assert_eq!(v["error"]["type"], kind, "{v}");
        assert_eq!(v["error"]["code"], code, "{v}");
        assert_eq!(v["error"]["param"], json!(param), "{v}");
    }
});

dtest!(decisions_unknown_model_404, {
    let app = build_router(mock_state(ready_gate(), ok_handler()));
    let mut b = body(vec![predicate()]);
    b["model"] = json!("nope");
    let (s, v) = call(&app, post_json("/v1/decisions", &b)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(v["error"]["type"], "not_found");
    assert_eq!(v["error"]["code"], "model_not_found");
    assert_eq!(v["error"]["param"], "model");
    assert_eq!(v["error"]["message"], "The model `nope` does not exist.");
});

dtest!(decisions_gate_unavailable_409, {
    let app = build_router(mock_state(DecisionsGate::Unavailable("secret reason".into()), ok_handler()));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(vec![predicate()]))).await;
    assert_eq!(s, StatusCode::CONFLICT);
    assert_eq!(v["error"]["type"], "capability_unsupported");
    assert_eq!(v["error"]["param"], "model");
    assert_eq!(
        v["error"]["message"],
        "Decision readout is not configured on this server for model `test-model`."
    );
    assert!(!v.to_string().contains("secret reason"));
});

dtest!(decisions_job_request_shape, {
    let seen: Arc<Mutex<Vec<laiath_api::engine_request::EngineRequest>>> = Default::default();
    let s2 = seen.clone();
    let mut inner = ok_handler();
    let app = build_router(mock_state(
        ready_gate(),
        Box::new(move |k, rx, job| {
            s2.lock().unwrap().push(job.engine_request.clone());
            inner(k, rx, job)
        }),
    ));
    let (s, _) = call(&app, post_json("/v1/decisions", &body(vec![predicate(), choice3()]))).await;
    assert_eq!(s, StatusCode::OK);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    for (r, n) in seen.iter().zip([2usize, 3]) {
        assert_eq!(r.model, "test-model");
        assert_eq!(r.messages.len(), 1);
        assert_eq!(r.messages[0].role, "user");
        assert!(r.messages[0].content.as_deref().unwrap().ends_with("<think>\n\n</think>\n\n"));
        assert_eq!(r.max_tokens, Some(1));
        assert_eq!(r.temperature, Some(1.0));
        assert_eq!(r.logprobs, Some(true));
        assert_eq!(r.top_logprobs, Some(n as u8));
        let e = r.extras.as_ref().unwrap();
        assert_eq!(e["engine.raw_prompt"], "true");
        assert_eq!(e["engine.disable_mtp"], "true");
        let want: Vec<String> = LETTER_IDS[..n].iter().map(|i| i.to_string()).collect();
        assert_eq!(e["engine.allowed_token_ids"], want.join(","));
    }
});

dtest!(decisions_serial_no_overlap, {
    let overlap = Arc::new(AtomicBool::new(false));
    let o2 = overlap.clone();
    let order: Arc<Mutex<Vec<String>>> = Default::default();
    let ord = order.clone();
    let app = build_router(mock_state(
        ready_gate(),
        Box::new(move |k, rx, job| {
            ord.lock().unwrap().push(format!("start{k}"));
            send_letters(&job, &[-0.1, -1.0]);
            thread::sleep(std::time::Duration::from_millis(50));
            if rx.try_recv().is_ok() {
                o2.store(true, Ordering::SeqCst);
            }
            ord.lock().unwrap().push(format!("done{k}"));
            let _ = job.done.send(Ok(outcome(5, 5)));
        }),
    ));
    let (s, _) = call(&app, post_json("/v1/decisions", &body(vec![predicate(), predicate(), predicate()]))).await;
    assert_eq!(s, StatusCode::OK);
    assert!(!overlap.load(Ordering::SeqCst), "job k+1 was queued before job k finished");
    assert_eq!(
        *order.lock().unwrap(),
        vec!["start0", "done0", "start1", "done1", "start2", "done2"]
    );
});

dtest!(decisions_job_error_fails_request, {
    let submitted = Arc::new(Mutex::new(0usize));
    let sub = submitted.clone();
    let fail_once = Arc::new(AtomicBool::new(true));
    let app = build_router(mock_state(
        ready_gate(),
        Box::new(move |_, _, job| {
            let mut n = sub.lock().unwrap();
            *n += 1;
            let idx = *n;
            drop(n);
            // The 2nd job of the first request fails; everything else answers.
            if idx == 2 && fail_once.swap(false, Ordering::SeqCst) {
                let _ = job.done.send(Err(ApiError::bad_request("p".repeat(400))));
            } else {
                send_letters(&job, &[-0.1, -1.0]);
                let _ = job.done.send(Ok(outcome(5, 5)));
            }
        }),
    ));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(vec![predicate(), predicate(), predicate()]))).await;
    assert_eq!(s, StatusCode::BAD_GATEWAY, "{v}");
    assert_eq!(v["error"]["type"], "backend_error");
    assert!(
        v["error"]["message"].as_str().unwrap().starts_with("the engine rejected a decision readout call (400)"),
        "{v}"
    );
    let msg = v["error"]["message"].as_str().unwrap();
    let detail = msg.split_once("(400): ").expect("status prefix").1;
    assert_eq!(detail.chars().count(), 300, "engine detail must be cut to 300 chars: {msg}");
    assert!(v.get("answers").is_none());
    assert_eq!(*submitted.lock().unwrap(), 2, "job 3 must not be submitted");
    let (s, v) = call(&app, post_json("/v1/decisions", &body(vec![predicate()]))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
});

dtest!(decisions_refusal_when_letter_missing, {
    let app = build_router(mock_state(
        ready_gate(),
        Box::new(|k, _, job| {
            if k == 0 {
                // Only the first of the two letters is present.
                let id = LETTER_IDS[0];
                let _ = job.tok_tx.try_send(TokenEvent::ContentLogprob {
                    text: "A".into(),
                    token_id: id,
                    logprob: -0.1,
                    top: vec![("A".into(), id, -0.1)],
                    bytes: vec![],
                });
            } else {
                send_letters(&job, &[-0.1, -1.0]);
            }
            let _ = job.done.send(Ok(outcome(5, 5)));
        }),
    ));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(vec![predicate(), predicate()]))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["answers"][0], json!({"type": "refusal", "name": "p"}));
    assert_eq!(v["answers"][1]["type"], "predicate");
});

dtest!(decisions_usage_sums, {
    let app = build_router(mock_state(
        ready_gate(),
        Box::new(|k, _, job| {
            send_letters(&job, &[-0.1, -1.0]);
            let _ = job.done.send(Ok(if k == 0 { outcome(100, 100) } else { outcome(100, 20) }));
        }),
    ));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(vec![predicate(), predicate()]))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "test-model");
    assert_eq!(v["usage"]["input_tokens"], 200);
    assert_eq!(v["usage"]["total_tokens"], 200);
    assert_eq!(v["usage"]["output_tokens"], 0);
    assert_eq!(v["usage"]["input_tokens_details"]["cached_tokens"], 80);
});

dtest!(decisions_response_shape_matches_ms1, {
    let app = build_router(mock_state(ready_gate(), ok_handler()));
    let (s, v) = call(&app, post_json("/v1/decisions", &body(vec![predicate(), choice3(), score3()]))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let a = &v["answers"];
    assert_eq!(a.as_array().unwrap().len(), 3);
    assert_eq!(a[0]["type"], "predicate");
    assert_eq!(a[0]["name"], "p");
    assert!(a[0]["probability"].as_f64().unwrap() > 0.5);
    assert_eq!(a[1]["type"], "choice");
    assert_eq!(a[1]["choice"], "x");
    assert!(a[1]["confidence"].is_number());
    let probs = a[1]["probabilities"].as_array().unwrap();
    assert_eq!(probs.len(), 3);
    assert_eq!(probs[1]["value"], "y");
    let sum: f64 = probs.iter().map(|p| p["probability"].as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-9);
    assert_eq!(a[2]["type"], "score");
    assert!(a[2]["score"].is_number() && a[2]["confidence"].is_number());
    assert_eq!(a[2]["probabilities"][0]["label"], "low");
    assert_eq!(a[2]["probabilities"][2]["value"], 2);
    assert!(v["usage"].is_object());
});

dtest!(completions_still_work_after_decisions, {
    let app = build_router(mock_state(
        ready_gate(),
        Box::new(|_, _, job| {
            let _ = job.tok_tx.try_send(TokenEvent::Content("hi".into()));
            let _ = job.done.send(Ok(outcome(3, 3)));
        }),
    ));
    let (s, v) = call(
        &app,
        post_json("/v1/completions", &json!({"model": "test-model", "prompt": "hello", "max_tokens": 4})),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["choices"][0]["text"], "hi");
    assert_eq!(v["usage"]["prompt_tokens"], 3);
});

mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
