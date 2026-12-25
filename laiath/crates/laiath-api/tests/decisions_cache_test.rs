// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! Exact result cache of `POST /v1/decisions` over HTTP against a mock engine on the std
//! `mpsc::Receiver<Job>`: a hit runs no engine job, every part of the key matters, only normal answers are
//! stored, and a request that cannot be cached safely is refused (never silently uncached).
//! Run with `--features "sycl,http"`.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc, Mutex, OnceLock};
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

fn build_state(job_tx: mpsc::Sender<Job>, gate: DecisionsGate) -> AppState {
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

fn post(body: &Value, tenant: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("POST").uri("/v1/decisions").header("content-type", "application/json");
    if let Some(t) = tenant {
        b = b.header("x-laiath-tenant", t);
    }
    b.body(Body::from(body.to_string())).unwrap()
}

async fn call(state: AppState, body: &Value, tenant: Option<&str>) -> (StatusCode, Value) {
    let resp = build_router(state).oneshot(post(body, tenant)).await.unwrap();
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

fn cached(extra: Value) -> Value {
    let mut b = body(json!({"cache": {"scope": "tenant", "ttl_s": 60, "versions": {"policy": "7", "schema": "1", "external_state": "2"}}}));
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn jobs(log: &Arc<Mutex<Vec<Seen>>>) -> usize {
    log.lock().unwrap().len()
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

async fn miss(what: &str, st: AppState, b: Value, tenant: Option<&str>) {
    let (code, v) = call(st, &b, tenant).await;
    assert_eq!(code, StatusCode::OK, "{what}: {v}");
    assert_eq!(v["x_meta"]["cache"]["result_source"], "model", "{what} must not hit");
}

fn sure_engine(gate: DecisionsGate) -> (AppState, Arc<Mutex<Vec<Seen>>>) {
    mock(gate, Box::new(|_, j, _| letters(j, &SURE, 40)))
}

t1! {
    async fn a_repeat_is_answered_from_the_cache_without_any_engine_job() {
        let (st, log) = sure_engine(ready_gate());
        let (c1, v1) = call(st.clone(), &cached(json!({})), Some("tenant-a")).await;
        assert_eq!(c1, StatusCode::OK, "{v1}");
        assert_eq!(jobs(&log), 1);
        assert_eq!(v1["x_meta"]["cache"]["result_source"], "model");
        assert_eq!(v1["x_meta"]["cache"]["stored"], true);
        let (c2, v2) = call(st, &cached(json!({})), Some("tenant-a")).await;
        assert_eq!(c2, StatusCode::OK, "{v2}");
        assert_eq!(jobs(&log), 1, "a hit runs no engine job");
        assert_eq!(v2["x_meta"]["cache"]["result_source"], "exact_cache");
        assert_eq!(v2["answers"], v1["answers"]);
        assert_eq!(v2["usage"], v1["usage"]);
    }
}

t1! {
    async fn every_part_of_the_key_matters() {
        let (st, log) = sure_engine(ready_gate());
        call(st.clone(), &cached(json!({})), Some("tenant-a")).await;
        assert_eq!(jobs(&log), 1);
        let mut n = 1;
        // another tenant
        miss("tenant", st.clone(), cached(json!({})), Some("tenant-b")).await;
        n += 1;
        assert_eq!(jobs(&log), n);
        // another version tag value
        let mut b = cached(json!({}));
        b["cache"]["versions"]["policy"] = json!("8");
        miss("version value", st.clone(), b, Some("tenant-a")).await;
        n += 1;
        assert_eq!(jobs(&log), n);
        // an extra version tag
        let mut b = cached(json!({}));
        b["cache"]["versions"]["workspace"] = json!(12);
        miss("version name", st.clone(), b, Some("tenant-a")).await;
        n += 1;
        assert_eq!(jobs(&log), n);
        // another input
        miss("input", st.clone(), cached(json!({"input": "Other evidence."})), Some("tenant-a")).await;
        n += 1;
        assert_eq!(jobs(&log), n);
        // another question
        let mut b = cached(json!({}));
        b["questions"][0]["instructions"] = json!("Is it different?");
        miss("question", st.clone(), b, Some("tenant-a")).await;
        n += 1;
        assert_eq!(jobs(&log), n);
        // another think control
        miss("think", st.clone(), cached(json!({"think": "never"})), Some("tenant-a")).await;
        n += 1;
        assert_eq!(jobs(&log), n);
        // the original is still a hit, and a different TTL does not change the key
        let (_, v) = call(st.clone(), &cached(json!({})), Some("tenant-a")).await;
        assert_eq!(v["x_meta"]["cache"]["result_source"], "exact_cache");
        let mut b = cached(json!({}));
        b["cache"]["ttl_s"] = json!(120);
        let (_, v) = call(st, &b, Some("tenant-a")).await;
        assert_eq!(v["x_meta"]["cache"]["result_source"], "exact_cache");
        assert_eq!(jobs(&log), n);
    }
}

t1! {
    async fn formatting_of_the_request_json_does_not_matter() {
        let (st, log) = sure_engine(ready_gate());
        let mut a = cached(json!({}));
        a["questions"][0] = json!({"type": "predicate", "name": "p", "instructions": "Is it?"});
        let mut b = cached(json!({}));
        b["questions"][0] = json!({"instructions": "Is it?", "name": "p", "type": "predicate"});
        call(st.clone(), &a, Some("t")).await;
        let (_, v) = call(st, &b, Some("t")).await;
        assert_eq!(v["x_meta"]["cache"]["result_source"], "exact_cache");
        assert_eq!(jobs(&log), 1);
    }
}

t1! {
    async fn without_a_cache_object_or_with_scope_none_nothing_is_cached() {
        let (st, log) = sure_engine(ready_gate());
        for b in [body(json!({})), body(json!({"cache": {"scope": "none"}}))] {
            for _ in 0..2 {
                let (code, v) = call(st.clone(), &b, Some("t")).await;
                assert_eq!(code, StatusCode::OK, "{v}");
                assert_eq!(v["x_meta"]["cache"]["status"], "bypass", "{v}");
                assert_eq!(v["x_meta"]["cache"]["result_source"], "model", "{v}");
            }
        }
        assert_eq!(jobs(&log), 4);
    }
}

t1! {
    async fn a_request_that_cannot_be_cached_safely_is_refused_not_silently_uncached() {
        let (st, log) = sure_engine(ready_gate());
        let no_tenant = call(st.clone(), &cached(json!({})), None).await;
        assert_eq!(no_tenant.0, StatusCode::BAD_REQUEST, "{}", no_tenant.1);
        assert_eq!(no_tenant.1["error"]["code"], "cache_tenant_required");
        let blank_tenant = call(st.clone(), &cached(json!({})), Some("  ")).await;
        assert_eq!(blank_tenant.0, StatusCode::BAD_REQUEST);
        // a missing version does not excuse a missing tenant partition
        let no_tenant_no_versions = call(st.clone(), &body(json!({"cache": {"scope": "tenant"}})), None).await;
        assert_eq!(no_tenant_no_versions.0, StatusCode::BAD_REQUEST, "{}", no_tenant_no_versions.1);
        assert_eq!(no_tenant_no_versions.1["error"]["code"], "cache_tenant_required");
        let bad: Vec<(Value, &str)> = vec![
            (json!({"cache": {"scope": "tenant", "versions": "7"}}), "cache.versions"),
            (json!({"cache": {"scope": "tenant", "versions": {"p": ""}}}), "cache.versions.p"),
            (json!({"cache": {"scope": "tenant", "versions": {"p": 1.5}}}), "cache.versions.p"),
            (json!({"cache": {"scope": "tenant", "versions": {"p": "1"}, "ttl_s": 0}}), "cache.ttl_s"),
            (json!({"cache": {"scope": "tenant", "versions": {"p": "1"}, "ttl_s": 3601}}), "cache.ttl_s"),
            (json!({"cache": {"scope": "global", "versions": {"p": "1"}}}), "cache.scope"),
            (json!({"cache": {"versions": {"p": "1"}}}), "cache.scope"),
            (json!({"cache": {"scope": "tenant", "versions": {"p": "1"}, "exact": true}}), "cache"),
            (json!({"cache": "yes"}), "cache"),
        ];
        for (extra, param) in bad {
            let (code, v) = call(st.clone(), &body(extra.clone()), Some("t")).await;
            assert_eq!(code, StatusCode::BAD_REQUEST, "{extra}: {v}");
            assert_eq!(v["error"]["param"], param, "{extra}");
        }
        assert_eq!(jobs(&log), 0, "none of them reached the engine");
    }
}

t1! {
    async fn receipts_carry_the_key_version_and_the_remaining_freshness() {
        let (st, _log) = sure_engine(ready_gate());
        let kv = json!(laiath_api::decisions::cache::KEY_SCHEMA_VERSION);
        let (_, miss) = call(st.clone(), &cached(json!({})), Some("t")).await;
        let m = &miss["x_meta"]["cache"];
        assert_eq!((m["status"].as_str(), m["stored"].clone()), (Some("miss"), json!(true)), "{miss}");
        assert_eq!((&m["key_version"], &m["ttl_s"], &m["expires_in_s"]), (&kv, &json!(60), &json!(60)), "{miss}");
        let (_, hit) = call(st.clone(), &cached(json!({})), Some("t")).await;
        let m = &hit["x_meta"]["cache"];
        assert_eq!(m["status"], "hit", "{hit}");
        assert_eq!(m["key_version"], kv, "{hit}");
        assert_eq!(m["age_s"].as_u64().unwrap() + m["expires_in_s"].as_u64().unwrap(), m["ttl_s"].as_u64().unwrap(), "{hit}");
        // the entry's own TTL is reported even when the hit asked for another (the key excludes ttl_s)
        let mut b = cached(json!({}));
        b["cache"]["ttl_s"] = json!(120);
        let (_, hit) = call(st.clone(), &b, Some("t")).await;
        let m = &hit["x_meta"]["cache"];
        assert_eq!((m["ttl_s"].as_u64(), m["requested"]["ttl_s"].as_u64()), (Some(60), Some(120)), "{hit}");
        assert_eq!(m["age_s"].as_u64().unwrap() + m["expires_in_s"].as_u64().unwrap(), 60, "{hit}");
        // a bypass names the key version too, and has no freshness; no key material anywhere in the receipt
        let (_, bypass) = call(st, &body(json!({})), Some("t")).await;
        let m = &bypass["x_meta"]["cache"];
        assert_eq!((m["status"].as_str(), &m["key_version"]), (Some("bypass"), &kv), "{bypass}");
        assert!(m.get("expires_in_s").is_none(), "{bypass}");
        for v in [&miss, &hit, &bypass] {
            let known = ["status", "result_source", "key_version", "requested", "applied", "ttl_s", "age_s", "expires_in_s", "stored"];
            for k in v["x_meta"]["cache"].as_object().unwrap().keys() {
                assert!(known.contains(&k.as_str()), "unexpected receipt field {k} (key material?): {v}");
            }
        }
    }
}

t1! {
    async fn missing_versions_serve_uncached_with_versions_missing() {
        let (st, log) = sure_engine(ready_gate());
        let partial: Vec<Value> = vec![
            json!({"cache": {"scope": "tenant", "ttl_s": 60}}),
            json!({"cache": {"scope": "tenant", "ttl_s": 60, "versions": {}}}),
            json!({"cache": {"scope": "tenant", "ttl_s": 60, "versions": {"policy": "7"}}}),
            json!({"cache": {"scope": "tenant", "ttl_s": 60, "versions": {"policy": "7", "schema": "1"}}}),
            json!({"cache": {"scope": "tenant", "ttl_s": 60, "versions": {"policy": "7", "schema": "1", "other": "x"}}}),
        ];
        let mut served = 0;
        for extra in &partial {
            for _ in 0..2 {
                let (code, v) = call(st.clone(), &body(extra.clone()), Some("t")).await;
                assert_eq!(code, StatusCode::OK, "{extra}: {v}");
                let m = &v["x_meta"]["cache"];
                assert_eq!((m["status"].as_str(), m["result_source"].as_str()), (Some("bypass"), Some("model")), "{extra}: {v}");
                assert_eq!(m["applied"], json!({"scope": "none"}), "{v}");
                assert_eq!(m["requested"]["scope"], "tenant", "{v}");
                assert_eq!(m["degradation_reason"], "versions_missing", "{v}");
                assert_eq!(m["key_version"], json!(laiath_api::decisions::cache::KEY_SCHEMA_VERSION), "{v}");
                served += 1;
            }
        }
        assert_eq!(jobs(&log), served, "every request ran the model: nothing was read from or written to the cache");
        // a complete set is cached and hits
        let (_, first) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(first["x_meta"]["cache"]["status"], "miss", "{first}");
        let (_, second) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(second["x_meta"]["cache"]["status"], "hit", "{second}");
        assert!(second["x_meta"]["cache"].get("degradation_reason").is_none(), "{second}");
        assert_eq!(jobs(&log), served + 1);
        let resp = build_router(st).oneshot(Request::builder().uri("/v1/metrics").body(Body::empty()).unwrap()).await.unwrap();
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        let line = format!("laiath_decisions_cache_degraded_total{{reason=\"versions_missing\"}} {served}");
        assert!(text.lines().any(|l| l == line), "{text}");
    }
}

t1! {
    async fn an_entry_expires_after_its_ttl() {
        let (st, log) = sure_engine(ready_gate());
        let mut b = cached(json!({}));
        b["cache"]["ttl_s"] = json!(1);
        call(st.clone(), &b, Some("t")).await;
        let (_, v) = call(st.clone(), &b, Some("t")).await;
        assert_eq!(v["x_meta"]["cache"]["result_source"], "exact_cache");
        tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
        let (_, v) = call(st, &b, Some("t")).await;
        assert_eq!(v["x_meta"]["cache"]["result_source"], "model");
        assert_eq!(jobs(&log), 2);
    }
}

t1! {
    async fn a_refusal_is_never_stored() {
        // the engine lists only one of the two letters: the question is a refusal
        let (st, log) = mock(ready_gate(), Box::new(|_, j, _| letters(j, &SURE[..1], 40)));
        let (_, v1) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(v1["answers"][0]["type"], "refusal");
        assert_eq!(v1["x_meta"]["cache"]["stored"], false);
        assert_eq!(v1["x_meta"]["cache"]["not_stored_reason"], "refusal_or_degraded_answer");
        let (_, v2) = call(st, &cached(json!({})), Some("t")).await;
        assert_eq!(v2["x_meta"]["cache"]["result_source"], "model");
        assert_eq!(jobs(&log), 2);
    }
}

t1! {
    async fn autothink_normal_answer_is_stored_and_replays_its_decisions_meta() {
        let (st, log) = mock(
            ready_autothink_gate(None),
            Box::new(|k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                1 => chunk(j, "It is A.\n", 12, FinishReason::Stop),
                _ => letters(j, &SURE, 70),
            }),
        );
        let (_, v1) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(v1["x_meta"]["decisions"][0]["reason"], "thought_closed");
        assert_eq!(v1["x_meta"]["cache"]["stored"], true);
        assert_eq!(jobs(&log), 3);
        let (_, v2) = call(st, &cached(json!({})), Some("t")).await;
        assert_eq!(v2["x_meta"]["cache"]["result_source"], "exact_cache");
        assert_eq!(v2["x_meta"]["decisions"], v1["x_meta"]["decisions"]);
        assert_eq!(v2["answers"], v1["answers"]);
        assert_eq!(v2["usage"]["output_tokens"], 12);
        assert_eq!(jobs(&log), 3, "no thinking on a hit");
    }
}

t1! {
    async fn autothink_degraded_answer_is_not_stored() {
        let gate = ready_autothink_gate(Some(json!({"budget": 8, "chunk_tokens": 4})));
        let (st, log) = mock(
            gate,
            Box::new(|k, j, _| match k {
                0 => letters(j, &UNSURE, 40),
                1 | 2 => chunk(j, "part of a thought. ", 4, FinishReason::Length),
                _ => letters(j, &SURE, 70),
            }),
        );
        let (_, v) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "question_budget_exhausted");
        assert_eq!(v["x_meta"]["cache"]["stored"], false);
        assert_eq!(jobs(&log), 4);
    }
}

t1! {
    async fn model_identity_follows_the_weights_and_the_config() {
        use laiath_api::decisions::config::DecisionsGate;
        let id = |g: DecisionsGate| match g {
            DecisionsGate::Ready(m) => m.identity().unwrap().to_string(),
            DecisionsGate::Unavailable(r) => panic!("{r}"),
        };
        let (a, b) = (id(ready_gate()), id(ready_gate()));
        assert_eq!(a, b, "same weights and config in another directory: same identity");
        assert_ne!(a, id(ready_autothink_gate(None)), "other weights (causal flag) and config: other identity");
        assert_ne!(id(ready_autothink_gate(None)), id(ready_autothink_gate(Some(json!({"gate": 0.9})))), "other config");
    }
}

t1! {
    async fn metrics_report_hits_misses_stores_and_occupancy() {
        let (st, _log) = sure_engine(ready_gate());
        call(st.clone(), &cached(json!({})), Some("t")).await; // miss + store
        call(st.clone(), &cached(json!({})), Some("t")).await; // hit
        call(st.clone(), &cached(json!({})), Some("t")).await; // hit
        let resp = build_router(st)
            .oneshot(Request::builder().uri("/v1/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        for line in [
            "laiath_decisions_cache_hits_total{scope=\"process\"} 2",
            "laiath_decisions_cache_misses_total{scope=\"process\"} 1",
            "laiath_decisions_cache_stores_total{scope=\"process\"} 1",
            "laiath_decisions_cache_skipped_total{scope=\"process\"} 0",
            "laiath_decisions_cache_evictions_total{scope=\"process\"} 0",
            "laiath_decisions_cache_expirations_total{scope=\"process\"} 0",
            "laiath_decisions_cache_flushed_total{scope=\"process\"} 0",
            "laiath_decisions_cache_coalesced_total{scope=\"process\"} 0",
            "laiath_decisions_cache_bypass_total{scope=\"process\"} 0",
            "laiath_decisions_cache_avoided_questions_total{scope=\"process\"} 2",
            "laiath_decisions_cache_avoided_input_tokens_total{scope=\"process\"} 80",
            "laiath_decisions_cache_degraded_total{reason=\"scope_unsupported\"} 0",
            "laiath_decisions_cache_degraded_total{reason=\"cache_disabled\"} 0",
            "laiath_decisions_cache_lookup_seconds_count 3",
            "laiath_decisions_cache_hit_seconds_count 2",
            "laiath_decisions_cache_entries 1",
        ] {
            assert!(text.lines().any(|l| l == line), "missing `{line}` in:\n{text}");
        }
        assert!(text.lines().any(|l| l.starts_with("laiath_decisions_cache_bytes ") && !l.ends_with(" 0")));
    }
}

t1! {
    async fn every_response_carries_a_receipt_with_requested_and_applied() {
        let (st, _log) = sure_engine(ready_gate());
        let (_, miss) = call(st.clone(), &cached(json!({})), Some("t")).await;
        let (_, hit) = call(st.clone(), &cached(json!({})), Some("t")).await;
        let (_, plain) = call(st.clone(), &body(json!({})), None).await;
        let (_, none) = call(st, &body(json!({"cache": {"scope": "none"}})), None).await;
        let m = &miss["x_meta"]["cache"];
        assert_eq!((m["status"].as_str(), m["result_source"].as_str()), (Some("miss"), Some("model")));
        assert_eq!(m["requested"], json!({"scope": "tenant", "ttl_s": 60}));
        assert_eq!(m["applied"], json!({"scope": "tenant", "ttl_s": 60}));
        assert!(m.get("degradation_reason").is_none());
        let h = &hit["x_meta"]["cache"];
        assert_eq!((h["status"].as_str(), h["result_source"].as_str()), (Some("hit"), Some("exact_cache")));
        assert_eq!(h["applied"], json!({"scope": "tenant", "ttl_s": 60}));
        assert!(h["age_s"].is_u64());
        let p = &plain["x_meta"]["cache"];
        assert_eq!((p["status"].as_str(), p["result_source"].as_str()), (Some("bypass"), Some("model")));
        assert!(p.get("requested").is_none(), "no cache object, nothing was requested");
        assert_eq!(p["applied"], json!({"scope": "none"}));
        let n = &none["x_meta"]["cache"];
        assert_eq!(n["status"], "bypass");
        assert_eq!(n["requested"]["scope"], "none");
        assert!(n.get("degradation_reason").is_none(), "scope none is a choice, not a degradation");
    }
}

t1! {
    async fn session_and_request_scopes_are_answered_as_none_and_say_why() {
        let (st, log) = sure_engine(ready_gate());
        for scope in ["session", "request"] {
            // no tenant header and no versions needed: nothing is cached
            let b = body(json!({"cache": {"scope": scope, "ttl_s": 30}}));
            for _ in 0..2 {
                let (code, v) = call(st.clone(), &b, None).await;
                assert_eq!(code, StatusCode::OK, "{v}");
                let m = &v["x_meta"]["cache"];
                assert_eq!(m["status"], "bypass");
                assert_eq!(m["requested"], json!({"scope": scope, "ttl_s": 30}));
                assert_eq!(m["applied"], json!({"scope": "none"}));
                assert_eq!(m["degradation_reason"], "scope_unsupported");
                assert_eq!(m["key_version"], json!(laiath_api::decisions::cache::KEY_SCHEMA_VERSION), "{v}");
            }
        }
        assert_eq!(jobs(&log), 4, "nothing was served from a cache");
        let (code, v) = call(st, &body(json!({"cache": {"scope": "global"}})), None).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["param"], "cache.scope");
    }
}

t1! {
    async fn an_engine_failure_is_not_stored_and_the_next_request_computes() {
        let (st, log) = mock(
            ready_gate(),
            Box::new(|k, j, _| match k {
                0 => {
                    let _ = j.done.send(Err(ApiError::internal("boom".to_string())));
                }
                _ => letters(j, &SURE, 40),
            }),
        );
        let (code, v) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(code, StatusCode::BAD_GATEWAY, "{v}");
        let (code, v) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!(v["x_meta"]["cache"]["status"], "miss", "the failure left nothing behind");
        assert_eq!(v["x_meta"]["cache"]["stored"], true);
        let (_, v) = call(st, &cached(json!({})), Some("t")).await;
        assert_eq!(v["x_meta"]["cache"]["status"], "hit");
        assert_eq!(jobs(&log), 2);
    }
}

/// Mock engine whose first job waits until `release` is sent; later jobs answer at once.
fn gated_engine(gate: DecisionsGate) -> (AppState, Arc<Mutex<Vec<Seen>>>, mpsc::Sender<()>) {
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let (st, log) = mock(
        gate,
        Box::new(move |k, j, _| {
            if k == 0 {
                let _ = release_rx.lock().unwrap().recv();
            }
            letters(j, &SURE, 40)
        }),
    );
    (st, log, release_tx)
}

async fn settle() {
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
}

t1! {
    async fn concurrent_identical_requests_compute_once_and_agree() {
        let (st, log, release) = gated_engine(ready_gate());
        let tasks: Vec<_> = (0..3)
            .map(|_| {
                let st = st.clone();
                tokio::spawn(async move { call(st, &cached(json!({})), Some("tenant-a")).await })
            })
            .collect();
        settle().await; // the owner is inside the engine, the other two are waiting for it
        assert_eq!(jobs(&log), 1, "only the owner reached the engine");
        assert!(release.send(()).is_ok(), "send failed: receiver dropped");
        let mut results = Vec::new();
        for t in tasks {
            let (code, v) = t.await.unwrap();
            assert_eq!(code, StatusCode::OK, "{v}");
            results.push(v);
        }
        assert_eq!(jobs(&log), 1, "three identical requests, one computation");
        let sources: Vec<&str> = results.iter().map(|v| v["x_meta"]["cache"]["result_source"].as_str().unwrap()).collect();
        assert_eq!(sources.iter().filter(|s| **s == "model").count(), 1, "{sources:?}");
        for v in &results {
            assert_eq!(v["answers"], results[0]["answers"], "every request gets the same answer");
            if v["x_meta"]["cache"]["result_source"] == "exact_cache" {
                assert_eq!(v["x_meta"]["cache"]["coalesced"], true);
            }
        }
        let st = &build_router(st.clone());
        let resp = st.clone().oneshot(Request::builder().uri("/v1/metrics").body(Body::empty()).unwrap()).await.unwrap();
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        for line in [
            "laiath_decisions_cache_coalesced_total{scope=\"process\"} 2",
            "laiath_decisions_cache_hits_total{scope=\"process\"} 2",
            "laiath_decisions_cache_misses_total{scope=\"process\"} 1",
        ] {
            assert!(text.lines().any(|l| l == line), "missing `{line}` in:\n{text}");
        }
    }
}

t1! {
    async fn different_requests_do_not_wait_for_each_other() {
        let (st, log, release) = gated_engine(ready_gate());
        let first = {
            let st = st.clone();
            tokio::spawn(async move { call(st, &cached(json!({})), Some("tenant-a")).await })
        };
        settle().await;
        let other = {
            let st = st.clone();
            tokio::spawn(async move { call(st, &cached(json!({})), Some("tenant-b")).await })
        };
        settle().await;
        assert!(!other.is_finished(), "the engine is single-threaded in this mock, so the other request queues behind it");
        assert!(release.send(()).is_ok(), "send failed: receiver dropped");
        let (c1, _) = first.await.unwrap();
        let (c2, v2) = other.await.unwrap();
        assert_eq!((c1, c2), (StatusCode::OK, StatusCode::OK));
        assert_eq!(v2["x_meta"]["cache"]["result_source"], "model", "another tenant is not a waiter");
        assert_eq!(jobs(&log), 2);
    }
}

t1! {
    async fn a_cancelled_owner_hands_over_to_the_next_waiter() {
        let (st, log, release) = gated_engine(ready_gate());
        let owner = {
            let st = st.clone();
            tokio::spawn(async move { call(st, &cached(json!({})), Some("tenant-a")).await })
        };
        settle().await;
        let waiter = {
            let st = st.clone();
            tokio::spawn(async move { call(st, &cached(json!({})), Some("tenant-a")).await })
        };
        settle().await;
        owner.abort(); // the client of the owner goes away
        assert!(owner.await.unwrap_err().is_cancelled());
        release.send(()).unwrap(); // the abandoned job ends; nothing was stored by it
        let (code, v) = waiter.await.unwrap();
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!(v["x_meta"]["cache"]["result_source"], "model", "the waiter computed it itself");
        assert_eq!(v["x_meta"]["cache"]["stored"], true);
        assert_eq!(jobs(&log), 2);
        let (_, again) = call(st, &cached(json!({})), Some("tenant-a")).await;
        assert_eq!(again["x_meta"]["cache"]["result_source"], "exact_cache", "no reservation is left behind");
    }
}

t1! {
    async fn a_refused_answer_is_not_shared_with_the_waiters() {
        // the owner's answer is a refusal (no read-out), so it is not stored; the waiter computes its own
        let (st, log) = mock(
            ready_gate(),
            Box::new(|k, j, _| {
                if k == 0 {
                    let _ = j.done.send(Ok(outcome(40, 0, FinishReason::Length))); // no logprobs: refusal
                } else {
                    letters(j, &SURE, 40)
                }
            }),
        );
        let (_, first) = call(st.clone(), &cached(json!({})), Some("t")).await;
        assert_eq!(first["x_meta"]["cache"]["stored"], false);
        let (_, second) = call(st, &cached(json!({})), Some("t")).await;
        assert_eq!(second["x_meta"]["cache"]["result_source"], "model");
        assert_eq!(jobs(&log), 2);
    }
}

t1! {
    async fn requests_without_the_cache_are_counted_as_bypass() {
        let (st, _log) = sure_engine(ready_gate());
        call(st.clone(), &body(json!({})), None).await;
        call(st.clone(), &body(json!({"cache": {"scope": "none"}})), None).await;
        call(st.clone(), &body(json!({"cache": {"scope": "session"}})), None).await;
        let resp = build_router(st).oneshot(Request::builder().uri("/v1/metrics").body(Body::empty()).unwrap()).await.unwrap();
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        assert!(text.lines().any(|l| l == "laiath_decisions_cache_bypass_total{scope=\"process\"} 3"), "{text}");
        assert!(text.lines().any(|l| l == "laiath_decisions_cache_degraded_total{reason=\"scope_unsupported\"} 1"), "{text}");
        assert!(text.lines().any(|l| l == "laiath_decisions_cache_degraded_total{reason=\"cache_disabled\"} 0"), "{text}");
    }
}

async fn flush(st: AppState, body: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/admin/decisions/cache/flush")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = build_router(st).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

t1! {
    async fn a_tenant_flush_drops_only_that_tenants_entries() {
        let (st, log) = sure_engine(ready_gate());
        for t in ["tenant-a", "tenant-b"] {
            call(st.clone(), &cached(json!({})), Some(t)).await;
        }
        assert_eq!(jobs(&log), 2);
        let (code, v) = flush(st.clone(), r#"{"tenant": "tenant-a"}"#).await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!((v["flushed"].as_u64(), v["scope"].as_str()), (Some(1), Some("tenant")));
        let (_, a) = call(st.clone(), &cached(json!({})), Some("tenant-a")).await;
        assert_eq!(a["x_meta"]["cache"]["result_source"], "model", "tenant-a lost its entry");
        let (_, b) = call(st, &cached(json!({})), Some("tenant-b")).await;
        assert_eq!(b["x_meta"]["cache"]["result_source"], "exact_cache", "tenant-b kept its entry");
        assert_eq!(jobs(&log), 3);
    }
}

t1! {
    async fn a_full_flush_drops_everything_and_empty_body_means_all() {
        let (st, log) = sure_engine(ready_gate());
        for t in ["tenant-a", "tenant-b"] {
            call(st.clone(), &cached(json!({})), Some(t)).await;
        }
        let (code, v) = flush(st.clone(), "").await;
        assert_eq!(code, StatusCode::OK, "{v}");
        assert_eq!((v["flushed"].as_u64(), v["scope"].as_str()), (Some(2), Some("all")));
        assert_eq!(flush(st.clone(), "{}").await.1["flushed"], 0, "nothing left");
        for t in ["tenant-a", "tenant-b"] {
            let (_, v) = call(st.clone(), &cached(json!({})), Some(t)).await;
            assert_eq!(v["x_meta"]["cache"]["result_source"], "model");
        }
        assert_eq!(jobs(&log), 4);
    }
}

t1! {
    async fn flush_rejects_bad_bodies_and_reports_when_decisions_are_unavailable() {
        let (st, _) = sure_engine(ready_gate());
        for (body, param) in [("[]", "body"), ("not json", "body"), (r#"{"tenant": 5}"#, "tenant"), (r#"{"tenant": " "}"#, "tenant"), (r#"{"all": true}"#, "all")] {
            let (code, v) = flush(st.clone(), body).await;
            assert_eq!(code, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert_eq!(v["error"]["param"], param, "{body}");
        }
        let (st, _) = sure_engine(laiath_api::decisions::config::DecisionsGate::Unavailable("off".into()));
        let (code, v) = flush(st, "{}").await;
        assert_eq!(code, StatusCode::CONFLICT, "{v}");
        assert_eq!(v["error"]["type"], "capability_unsupported");
    }
}

mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
