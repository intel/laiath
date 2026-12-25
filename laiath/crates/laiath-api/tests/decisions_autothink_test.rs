// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! AutoThink `POST /v1/decisions` over HTTP against a mock engine on the std `mpsc::Receiver<Job>`:
//! the first read-out, the gate, the chunked thought (closed, budget, loop), the read-out after it,
//! the mixture, the per-request budget and every degraded case reported in `x_meta`.
//! Run with `--features "sycl,http"`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, OnceLock};
use std::thread;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use laiath_api::decisions::config::test_support::{ready_autothink_gate, ready_gate};
use laiath_api::decisions::config::DecisionsGate;
use laiath_api::engine::{ChatJob, Job, Outcome, TokenEvent};
use laiath_api::engine_metrics::EngineMetrics;
use laiath_api::error::ApiError;
use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

/// Every test reads the process env (`LAIATH_DECISIONS_THINK_BUDGET`); the one that sets it holds this lock,
/// and so do all the others.
static ENV: Mutex<()> = Mutex::new(());

fn env_lock() -> MutexGuard<'static, ()> {
    ENV.lock().unwrap_or_else(|e| e.into_inner())
}

fn build_state(job_tx: mpsc::Sender<Job>, gate: DecisionsGate) -> AppState {
    // These mocks answer `Job::Chat` one question at a time: pin the serial path (the batched path is `Job::Group`).
    static SERIAL: std::sync::Once = std::sync::Once::new();
    // SAFETY: runs once before the switch is first read; set to the same value by every caller of this helper.
    SERIAL.call_once(|| unsafe { std::env::set_var("LAIATH_DECISIONS_BATCHED", "off") });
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
        decisions: Arc::new(gate),
        model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
    }
}

fn outcome(prompt_tokens: u32, completion_tokens: u32, finish_reason: FinishReason) -> Outcome {
    Outcome {
        prompt_tokens,
        completion_tokens,
        reasoning_tokens: 0,
        content_tokens: completion_tokens,
        prefill_ms: 1,
        decode_ms: 1,
        server_ttft_ms: 1,
        sys_decode_active_ms: 0,
        sys_decode_tokens: 0,
        finish_reason,
        actual_prefill_tokens: prompt_tokens,
        cache_efficiency: 0.0,
        expert_cache_hit_rate: 0.0,
        histograms: None,
        features: laiath_api::engine::FeatureTrace::default(),
        error_detail: None,
        session_slot: 0,
        matched_stop_sequence: None,
    }
}

/// One job as the mock engine saw it.
#[derive(Clone, Debug)]
struct Seen {
    prompt: String,
    readout: bool,
    max_tokens: usize,
    seed: Option<String>,
    stop: Option<Value>,
}

fn seen_of(job: &ChatJob) -> Seen {
    let r = &job.engine_request;
    let extras = r.extras.as_ref().unwrap();
    Seen {
        prompt: r.messages[0].content.clone().unwrap(),
        readout: extras.contains_key("engine.allowed_token_ids"),
        max_tokens: r.max_tokens.unwrap(),
        seed: extras.get("engine.seed").cloned(),
        stop: r.stop.clone(),
    }
}

/// Answers a read-out job with the given logprobs for the question's option letters.
fn letters(job: ChatJob, lps: &[f32], prompt_tokens: u32) {
    let ids: Vec<u32> = job.engine_request.extras.as_ref().unwrap()["engine.allowed_token_ids"]
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let top: Vec<(String, u32, f32)> = ids.iter().zip(lps).map(|(i, lp)| (format!("t{i}"), *i, *lp)).collect();
    let _ = job.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: lps[0], top, bytes: vec![] });
    let _ = job.done.send(Ok(outcome(prompt_tokens, 1, FinishReason::Length)));
}

/// Answers a thought chunk with `text`.
fn chunk(job: ChatJob, text: &str, tokens: u32, finish: FinishReason) {
    let _ = job.tok_tx.try_send(TokenEvent::Content(text.to_string()));
    let _ = job.done.send(Ok(outcome(50, tokens, finish)));
}

type Handler = Box<dyn FnMut(usize, ChatJob, &Seen) + Send>;

/// Mock engine: `handler(k, job, seen)` answers the k-th job (0-based); every job is recorded in `log`.
fn mock(gate: DecisionsGate, mut handler: Handler) -> (AppState, Arc<Mutex<Vec<Seen>>>) {
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let log: Arc<Mutex<Vec<Seen>>> = Arc::default();
    let sink = log.clone();
    thread::spawn(move || {
        let mut k = 0;
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let seen = seen_of(&job);
            sink.lock().unwrap().push(seen.clone());
            handler(k, job, &seen);
            k += 1;
        }
    });
    (build_state(job_tx, gate), log)
}

fn post(body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/decisions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn call(state: AppState, body: &Value) -> (StatusCode, Value) {
    let resp = build_router(state).oneshot(post(body)).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn body(extra: Value) -> Value {
    let mut b = json!({
        "model": "test-model", "input": "Evidence.",
        "questions": [{"type": "predicate", "name": "p", "instructions": "Is it?"}],
    });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

const SURE: [f32; 2] = [0.0, -10.0];
const UNSURE: [f32; 2] = [-0.69, -0.70];
const THOUGHT: &str = "The evidence says yes, so the answer is A.\n";

fn probability(v: &Value, i: usize) -> f64 {
    v["answers"][i]["probability"].as_f64().unwrap()
}

macro_rules! t1 {
    ($($item:item)*) => {$(
        #[laiath_test_macros::laiath_test(
            wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
            model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
            judgment = "deterministic-assert"
        )]
        #[tokio::test]
        $item
    )*};
}

t1! {
    async fn confident_question_is_one_pass() {
        let _g = env_lock();
        let (st, log) = mock(ready_autothink_gate(None), Box::new(|_, j, _| letters(j, &SURE, 40)));
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(v["x_meta"]["decisions"][0]["mode"], "one_pass");
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "confident");
        assert_eq!(v["x_meta"]["decisions"][0]["think_tokens"], 0);
        assert_eq!(v["usage"]["output_tokens"], 0);
    }
}

t1! {
    async fn unsure_question_thinks_reads_again_and_mixes() {
        let _g = env_lock();
        let (st, log) = mock(
            ready_autothink_gate(None),
            Box::new(|k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                1 => chunk(j, THOUGHT, 12, FinishReason::Stop),
                _ => letters(j, &SURE, 70),
            }),
        );
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        let seen = log.lock().unwrap().clone();
        assert_eq!(seen.len(), 3);
        // the thought: thinking-on prompt, forced prefix, stop at </think>, seeded
        assert!(!seen[1].readout && seen[1].prompt.ends_with("<think>\nLet me work through this carefully, step by step.\n"), "{}", seen[1].prompt);
        assert_eq!(seen[1].max_tokens, 1024);
        assert_eq!(seen[1].stop, Some(json!(["</think>"])));
        assert!(seen[1].seed.is_some());
        // the read-out after it: base + whole thought + closing text
        assert!(seen[2].readout);
        assert!(seen[2].prompt.contains("Let me work through this carefully, step by step.\nThe evidence says yes, so the answer is A."));
        assert!(seen[2].prompt.ends_with("\n</think>\n\n"));
        // final = 0.25 * p0 + 0.75 * p1 (both read at the fixture's noul temperature 1.2662)
        let t = 1.2662_f64;
        let soft = |lps: [f32; 2]| {
            let m = lps[0].max(lps[1]) as f64;
            let e: Vec<f64> = lps.iter().map(|x| ((*x as f64 - m) / t).exp()).collect();
            e[0] / (e[0] + e[1])
        };
        // the read-out after the thought is re-read at think_temperature 1.0: p ** (1.2662 / 1.0), normalised
        let retempered = |p: f64| {
            let (a, b) = (p.powf(t), (1.0 - p).powf(t));
            a / (a + b)
        };
        let p = 0.25 * soft(UNSURE) + 0.75 * retempered(soft(SURE));
        assert!((probability(&v, 0) - p).abs() < 1e-6, "{} vs {p}", probability(&v, 0));
        let m = &v["x_meta"]["decisions"][0];
        assert_eq!((m["mode"].as_str(), m["reason"].as_str(), m["think_tokens"].as_u64()), (Some("thought"), Some("thought_closed"), Some(12)));
        assert_eq!(v["usage"]["output_tokens"], 12);
        assert_eq!(v["usage"]["output_tokens_details"]["reasoning_tokens"], 12);
        assert_eq!(v["usage"]["input_tokens"], 40);
    }
}

t1! {
    async fn think_never_skips_thinking() {
        let _g = env_lock();
        let (st, log) = mock(ready_autothink_gate(None), Box::new(|_, j, _| letters(j, &UNSURE, 40)));
        let (code, v) = call(st, &body(json!({"think": "never"}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "think_never");
        let (st, _) = mock(ready_autothink_gate(None), Box::new(|_, j, _| letters(j, &UNSURE, 40)));
        let (code, v) = call(st, &body(json!({"think": "always"}))).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["param"], "think");
    }
}

t1! {
    async fn budget_runs_out_in_chunks_and_the_thought_is_cut() {
        let _g = env_lock();
        let gate = ready_autothink_gate(Some(json!({"budget": 8, "chunk_tokens": 4})));
        let (st, log) = mock(
            gate,
            Box::new(|k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                1 | 2 => chunk(j, if k == 1 { "First part of the thought. " } else { "Second part. " }, 4, FinishReason::Length),
                _ => letters(j, &SURE, 70),
            }),
        );
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        let seen = log.lock().unwrap().clone();
        assert_eq!(seen.len(), 4, "readout, two chunks, readout");
        assert_eq!((seen[1].max_tokens, seen[2].max_tokens), (4, 4));
        // chunk 2 continues the text of chunk 1 and gets the next seed
        assert!(seen[2].prompt.ends_with("First part of the thought. "));
        let (s1, s2): (u64, u64) = (seen[1].seed.as_ref().unwrap().parse().unwrap(), seen[2].seed.as_ref().unwrap().parse().unwrap());
        assert_eq!(s2, (s1 + 7919) % (1 << 31));
        assert!(seen[3].prompt.ends_with("I have to decide now with what I have worked out so far.\n</think>\n\n"), "{}", seen[3].prompt);
        let m = &v["x_meta"]["decisions"][0];
        assert_eq!((m["mode"].as_str(), m["reason"].as_str(), m["think_tokens"].as_u64()), (Some("thought"), Some("question_budget_exhausted"), Some(8)));
    }
}

t1! {
    async fn looping_thought_is_cut_and_reported() {
        let _g = env_lock();
        let gate = ready_autothink_gate(Some(json!({"chunk_tokens": 64})));
        let looped = format!("It is A because the date is early. {}", "So the answer is A. ".repeat(30));
        let (st, log) = mock(
            gate,
            Box::new(move |k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                1 => chunk(j, &looped, 64, FinishReason::Length),
                _ => letters(j, &SURE, 70),
            }),
        );
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        let seen = log.lock().unwrap().clone();
        assert_eq!(seen.len(), 3, "the loop ends the thought after one chunk");
        assert!(seen[2].prompt.ends_with("\n</think>\n\n") && !seen[2].prompt.contains("I have to decide now"));
        assert!(seen[2].prompt.len() < seen[1].prompt.len() + 400, "the loop is mostly dropped");
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "loop_cut");
    }
}

t1! {
    async fn request_budget_is_shared_and_reported() {
        let _g = env_lock();
        // SAFETY: serialized by ENV; removed before the assertions.
        unsafe { std::env::set_var("LAIATH_DECISIONS_THINK_BUDGET", "120") };
        let gate = ready_autothink_gate(Some(json!({"budget": 80, "chunk_tokens": 0})));
        let (st, log) = mock(
            gate,
            Box::new(|_, j, s| {
                if s.readout {
                    letters(j, &UNSURE, 40)
                } else {
                    chunk(j, THOUGHT, s.max_tokens as u32, FinishReason::Length)
                }
            }),
        );
        let mut b = body(json!({}));
        b["questions"] = json!([
            {"type": "predicate", "name": "a", "instructions": "One?"},
            {"type": "predicate", "name": "b", "instructions": "Two?"},
            {"type": "predicate", "name": "c", "instructions": "Three?"},
        ]);
        let (code, v) = call(st, &b).await;
        unsafe { std::env::remove_var("LAIATH_DECISIONS_THINK_BUDGET") };
        assert_eq!(code, StatusCode::OK, "{v}");
        let metas = v["x_meta"]["decisions"].as_array().unwrap();
        // 80 for the first question; 40 are left for the second (cut by the request budget); none for the third
        assert_eq!((metas[0]["reason"].as_str(), metas[0]["think_tokens"].as_u64()), (Some("question_budget_exhausted"), Some(80)));
        assert_eq!((metas[1]["reason"].as_str(), metas[1]["think_tokens"].as_u64()), (Some("request_budget_exhausted"), Some(40)));
        assert_eq!((metas[2]["mode"].as_str(), metas[2]["reason"].as_str()), (Some("one_pass"), Some("request_budget_exhausted")));
        assert_eq!(v["usage"]["output_tokens"], 120);
        // 3 first read-outs + (thought + read-out) twice
        assert_eq!(log.lock().unwrap().len(), 3 + 4);
    }
}

t1! {
    async fn no_room_in_the_context_is_reported() {
        let _g = env_lock();
        let (st, log) = mock(ready_autothink_gate(None), Box::new(|_, j, _| letters(j, &UNSURE, 4090)));
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "no_context_room");
    }
}

t1! {
    async fn failed_readout_after_the_thought_keeps_the_first_answer_and_says_so() {
        let _g = env_lock();
        let (st, _) = mock(
            ready_autothink_gate(None),
            Box::new(|k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                1 => chunk(j, THOUGHT, 12, FinishReason::Stop),
                _ => {
                    // the second read-out lists only one of the two letters
                    letters(j, &SURE[..1], 70)
                }
            }),
        );
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        let t = 1.2662_f64;
        let m = UNSURE[0].max(UNSURE[1]) as f64;
        let e: Vec<f64> = UNSURE.iter().map(|x| ((*x as f64 - m) / t).exp()).collect();
        assert!((probability(&v, 0) - e[0] / (e[0] + e[1])).abs() < 1e-6);
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "post_thought_readout_failed");
        assert_eq!(v["x_meta"]["decisions"][0]["think_tokens"], 12);
    }
}

t1! {
    async fn engine_failure_while_thinking_fails_the_request() {
        let _g = env_lock();
        let (st, _) = mock(
            ready_autothink_gate(None),
            Box::new(|k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                _ => {
                    let _ = j.done.send(Err(ApiError::internal("boom".to_string())));
                }
            }),
        );
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::BAD_GATEWAY, "{v}");
        assert_eq!(v["error"]["type"], "backend_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("boom"));
    }
}

t1! {
    async fn instant_model_never_thinks_and_reports_no_decisions_meta() {
        let _g = env_lock();
        let (st, log) = mock(ready_gate(), Box::new(|_, j, _| letters(j, &UNSURE, 40)));
        let (code, v) = call(st, &body(json!({}))).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(v["x_meta"].get("decisions").is_none(), "an Instant model has no think report: {v}");
        assert_eq!(v["x_meta"]["cache"]["status"], "bypass", "the only x_meta of a request without a cache object");
        assert_eq!(v["usage"]["output_tokens"], 0);
    }
}

mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
